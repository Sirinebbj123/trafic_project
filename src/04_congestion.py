
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (StringIndexer, OneHotEncoder, VectorAssembler,
                                StandardScaler)
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (MulticlassClassificationEvaluator,
                                   ClusteringEvaluator)

from common import (get_spark, ensure_dirs, save_json, load_json,
                    congestion_level_col, CLEAN_PATH, MODELS_DIR, OUTPUTS_DIR,
                    FIGURES_DIR, THRESHOLDS_PATH, SPLIT_DATE, CONGESTION_LABELS,
                    CALENDAR_FEATURES, WEATHER_FEATURES, LAG_FEATURES)

LABEL = "congestion_level"


def class_metrics(pred, name, label_col=LABEL, pred_col="prediction"):
    out = {"approche": name}
    for m in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
        ev = MulticlassClassificationEvaluator(labelCol=label_col,
                                               predictionCol=pred_col, metricName=m)
        out[m] = round(ev.evaluate(pred), 4)
    # rappel de la classe "Congestionné" (la plus importante à détecter)
    ev = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col,
                                           metricName="recallByLabel", metricLabel=2.0)
    out["rappel_congestion"] = round(ev.evaluate(pred), 4)
    print(f"   {name:32s} acc={out['accuracy']:.4f}  F1={out['f1']:.4f}  "
          f"rappel(Congestionné)={out['rappel_congestion']:.4f}")
    return out


def confusion(pred, name, pred_col="prediction"):
    cm = (pred.groupBy(LABEL).pivot(pred_col, [0.0, 1.0, 2.0]).count()
          .fillna(0).orderBy(LABEL).toPandas().set_index(LABEL))
    cm.index = [CONGESTION_LABELS[int(i)] for i in cm.index]
    cm.columns = [CONGESTION_LABELS[int(float(c))] for c in cm.columns]
    print(f"\n   Matrice de confusion — {name} (lignes = réel, colonnes = prédit)")
    print(cm.to_string())
    plt.figure(figsize=(5, 4))
    plt.imshow(cm.values, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, int(cm.values[i, j]), ha="center", va="center")
    plt.xticks(range(3), cm.columns); plt.yticks(range(3), cm.index)
    plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title(name)
    plt.tight_layout()
    fname = name.replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(FIGURES_DIR, f"20_confusion_{fname}.png"), dpi=110)
    plt.close()
    return cm


def main():
    ensure_dirs()
    spark = get_spark("04_Congestion")
    thresholds = load_json(THRESHOLDS_PATH)
    df = spark.read.parquet(CLEAN_PATH)
    train_all = df.filter(F.col("ts") < SPLIT_DATE).cache()
    test_all = df.filter(F.col("ts") >= SPLIT_DATE).cache()
    print(f"Seuils : Fluide < {thresholds['seuil_dense']:.0f} <= Dense < "
          f"{thresholds['seuil_congestion']:.0f} <= Congestionné")

    results = []

    # ================= A. Classification supervisée =================
    print("\n=== A. Classification supervisée (Random Forest) ===")
    for sc, feats in [("sans_lags", CALENDAR_FEATURES + WEATHER_FEATURES),
                      ("avec_lags", CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES)]:
        train = train_all.dropna(subset=feats)
        test = test_all.dropna(subset=feats)
        pipe = Pipeline(stages=[
            StringIndexer(inputCol="weather_main", outputCol="weather_idx",
                          handleInvalid="keep"),
            OneHotEncoder(inputCols=["weather_idx"], outputCols=["weather_vec"],
                          handleInvalid="keep"),
            VectorAssembler(inputCols=feats + ["weather_vec"], outputCol="features",
                            handleInvalid="skip"),
            RandomForestClassifier(labelCol=LABEL, numTrees=80, maxDepth=12, seed=42),
        ])
        model = pipe.fit(train)
        pred = model.transform(test)
        name = f"RF classification ({sc})"
        results.append(class_metrics(pred, name))
        confusion(pred, name)
        model.write().overwrite().save(os.path.join(MODELS_DIR, f"congestion_rf_{sc}"))

    # ================= B. Régression + seuils =================
    print("\n=== B. Régression puis application des seuils ===")
    for sc in ["sans_lags", "avec_lags"]:
        path = os.path.join(MODELS_DIR, f"regression_{sc}")
        if not os.path.exists(path):
            print(f"   (modèle {path} absent : exécutez d'abord 03_prediction.py)")
            continue
        reg = PipelineModel.load(path)
        test = test_all if sc == "sans_lags" else test_all.dropna(subset=LAG_FEATURES)
        pred = reg.transform(test).withColumn(
            "pred_level", congestion_level_col(F.col("prediction"), thresholds)
            .cast("double"))
        name = f"Regression + seuils ({sc})"
        results.append(class_metrics(pred, name, pred_col="pred_level"))
        confusion(pred, name, pred_col="pred_level")

    # ================= C. K-Means =================
    print("\n=== C. Clustering K-Means (non supervisé) ===")
    km_feats = ["traffic_volume", "hour_sin", "hour_cos", "is_weekend"]
    assembler = VectorAssembler(inputCols=km_feats, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                            withMean=True, withStd=True)
    sil_scores = {}
    for k in [3, 4, 5, 6]:
        m = Pipeline(stages=[assembler, scaler,
                             KMeans(k=k, seed=42, featuresCol="features")]).fit(train_all)
        p = m.transform(test_all)
        sil_scores[k] = round(ClusteringEvaluator(featuresCol="features").evaluate(p), 4)
        print(f"   k={k} -> silhouette = {sil_scores[k]}")
    best_k = max(sil_scores, key=sil_scores.get)
    km_model = Pipeline(stages=[assembler, scaler,
                                KMeans(k=best_k, seed=42, featuresCol="features")]
                        ).fit(train_all)
    km_pred = km_model.transform(test_all)
    clusters = (km_pred.groupBy("prediction")
                .agg(F.count("*").alias("n_heures"),
                     F.round(F.avg("traffic_volume")).alias("volume_moyen"),
                     F.round(F.avg("hour"), 1).alias("heure_moyenne"),
                     F.round(F.avg("is_weekend"), 2).alias("part_weekend"))
                .orderBy("volume_moyen"))
    print(f"\n   Profil des {best_k} clusters (meilleur score silhouette) :")
    clusters.show()
    print("   Croisement clusters x niveaux définis par seuils :")
    km_pred.groupBy("prediction").pivot("congestion_label", CONGESTION_LABELS) \
        .count().fillna(0).orderBy("prediction").show()
    clusters_pd = clusters.toPandas()

    # ================= D. Détection d'anomalies =================
    print("\n=== D. Détection de situations anormales (score z) ===")
    # profil "normal" = moyenne et écart-type par heure x jour (jours non fériés)
    profile = (train_all.filter("is_holiday = 0")
               .groupBy("hour", "day_of_week")
               .agg(F.avg("traffic_volume").alias("vol_attendu"),
                    F.stddev("traffic_volume").alias("vol_std")))
    anom = (test_all.join(profile, ["hour", "day_of_week"], "left")
            .withColumn("z", (F.col("traffic_volume") - F.col("vol_attendu")) /
                        F.greatest(F.col("vol_std"), F.lit(50.0)))
            .withColumn("type_anomalie",
                        F.when(F.col("is_holiday") == 1, "Jour férié (explicable)")
                         .when(F.col("z") > 3, "Pic inhabituel")
                         .when(F.col("z") < -3, "Chute inhabituelle")
                         .otherwise("Normal")))
    anom.groupBy("type_anomalie").count().show()
    print("   Anomalies les plus fortes :")
    top = (anom.filter(F.col("type_anomalie").isin("Pic inhabituel",
                                                   "Chute inhabituelle"))
           .select("ts", "traffic_volume", F.round("vol_attendu").alias("attendu"),
                   F.round("z", 2).alias("z"), "weather_main", "temp_c", "snow_1h")
           .orderBy(F.desc(F.abs("z"))))
    top.show(15, truncate=False)
    print("   Météo pendant les chutes inhabituelles :")
    anom.filter(F.col("type_anomalie") == "Chute inhabituelle") \
        .groupBy("weather_main").count().orderBy(F.desc("count")).show()
    top.limit(200).toPandas().to_csv(os.path.join(OUTPUTS_DIR, "anomalies.csv"),
                                     index=False)
    n_anom = anom.groupBy("type_anomalie").count().toPandas()

    # ================= Sauvegardes =================
    pd.DataFrame(results).to_csv(os.path.join(OUTPUTS_DIR,
                                              "resultats_congestion.csv"), index=False)
    save_json({"seuils": thresholds, "classification": results,
               "kmeans_silhouette": sil_scores, "kmeans_k_retenu": best_k,
               "kmeans_clusters": clusters_pd.to_dict(orient="records"),
               "anomalies": n_anom.to_dict(orient="records")},
              os.path.join(OUTPUTS_DIR, "resultats_congestion.json"))
    print("\n=== Récapitulatif ===")
    print(pd.DataFrame(results).to_string(index=False))

    # graphique : niveaux de congestion par heure (semaine)
    lv = (df.filter("is_weekend = 0").groupBy("hour")
          .pivot("congestion_label", CONGESTION_LABELS).count().fillna(0)
          .orderBy("hour").toPandas())
    tot = lv[CONGESTION_LABELS].sum(axis=1)
    plt.figure(figsize=(10, 4.5))
    bottom = np.zeros(len(lv))
    for lab, col in zip(CONGESTION_LABELS, ["#4caf50", "#ff9800", "#e53935"]):
        plt.bar(lv["hour"], lv[lab] / tot, bottom=bottom, label=lab, color=col)
        bottom += lv[lab] / tot
    plt.xlabel("Heure"); plt.ylabel("Part des heures")
    plt.title("Niveaux de congestion par heure (jours de semaine)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "21_congestion_par_heure.png"), dpi=110)
    plt.close()
    print(f"\nRésultats dans {OUTPUTS_DIR}")
    spark.stop()


if __name__ == "__main__":
    main()
