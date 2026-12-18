
import os
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import (LinearRegression, RandomForestRegressor,
                                   GBTRegressor)
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit

from common import (get_spark, ensure_dirs, save_json, CLEAN_PATH, MODELS_DIR,
                    OUTPUTS_DIR, FIGURES_DIR, SPLIT_DATE, CALENDAR_FEATURES,
                    WEATHER_FEATURES, LAG_FEATURES)

LABEL = "traffic_volume"


def evaluate(pred, name, scenario):
    res = {"scenario": scenario, "modele": name}
    for m in ["rmse", "mae", "r2"]:
        ev = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction",
                                 metricName=m)
        res[m] = round(ev.evaluate(pred), 4)
    print(f"   {scenario:10s} | {name:18s} | RMSE={res['rmse']:8.1f} "
          f"MAE={res['mae']:8.1f}  R²={res['r2']:.4f}")
    return res


def build_pipeline(features, model):
    indexer = StringIndexer(inputCol="weather_main", outputCol="weather_idx",
                            handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=["weather_idx"], outputCols=["weather_vec"],
                            handleInvalid="keep")
    assembler = VectorAssembler(inputCols=features + ["weather_vec"],
                                outputCol="features", handleInvalid="skip")
    return Pipeline(stages=[indexer, encoder, assembler, model])


def main():
    tune = "--tune" in sys.argv
    ensure_dirs()
    spark = get_spark("03_Prediction")

    df = spark.read.parquet(CLEAN_PATH)
    train_all = df.filter(F.col("ts") < SPLIT_DATE).cache()
    test_all = df.filter(F.col("ts") >= SPLIT_DATE).cache()
    print(f"Train : {train_all.count()} lignes | Test : {test_all.count()} lignes "
          f"(coupure au {SPLIT_DATE})")

    results = []

    # ---------------- Baseline : moyenne par heure x jour ----------------
    print("\n=== Baseline ===")
    profile = train_all.groupBy("hour", "day_of_week").agg(
        F.avg(LABEL).alias("prediction"))
    base_pred = test_all.join(profile, ["hour", "day_of_week"], "left")
    for sc in ["sans_lags", "avec_lags"]:
        t = base_pred if sc == "sans_lags" else base_pred.dropna(subset=LAG_FEATURES)
        results.append(evaluate(t, "Baseline_heure_jour", sc))

    scenarios = {
        "sans_lags": CALENDAR_FEATURES + WEATHER_FEATURES,
        "avec_lags": CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES,
    }
    best = {}

    for sc, feats in scenarios.items():
        print(f"\n=== Scénario {sc} : {len(feats)} variables + météo encodée ===")
        train = train_all.dropna(subset=feats) if sc == "avec_lags" else train_all
        test = test_all.dropna(subset=feats) if sc == "avec_lags" else test_all

        models = {
            "LinearRegression": LinearRegression(labelCol=LABEL, regParam=0.1),
            "RandomForest": RandomForestRegressor(labelCol=LABEL, numTrees=80,
                                                  maxDepth=12, seed=42),
            "GBT": GBTRegressor(labelCol=LABEL, maxIter=80, maxDepth=6,
                                stepSize=0.1, seed=42),
        }
        for name, model in models.items():
            t0 = time.time()
            if tune and name == "GBT":
                grid = (ParamGridBuilder()
                        .addGrid(model.maxDepth, [5, 7])
                        .addGrid(model.maxIter, [60, 120]).build())
                tvs = TrainValidationSplit(
                    estimator=build_pipeline(feats, model),
                    estimatorParamMaps=grid, trainRatio=0.8, seed=42,
                    evaluator=RegressionEvaluator(labelCol=LABEL, metricName="rmse"))
                fitted = tvs.fit(train).bestModel
            else:
                fitted = build_pipeline(feats, model).fit(train)
            pred = fitted.transform(test)
            r = evaluate(pred, name, sc)
            r["temps_entrainement_s"] = round(time.time() - t0, 1)
            results.append(r)
            if sc not in best or r["rmse"] < best[sc][0]["rmse"]:
                best[sc] = (r, fitted, pred)

    # ---------------- Sauvegardes ----------------
    for sc, (r, fitted, pred) in best.items():
        path = os.path.join(MODELS_DIR, f"regression_{sc}")
        fitted.write().overwrite().save(path)
        print(f"\nMeilleur modèle {sc} : {r['modele']} -> {path}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OUTPUTS_DIR, "resultats_regression.csv"), index=False)
    save_json({"resultats": results,
               "meilleur": {sc: v[0] for sc, v in best.items()},
               "split_date": SPLIT_DATE},
              os.path.join(OUTPUTS_DIR, "resultats_regression.json"))
    print("\n=== Tableau récapitulatif ===")
    print(res_df.to_string(index=False))

    # ---------------- Graphiques ----------------
    for sc, (r, fitted, pred) in best.items():
        # 1) réel vs prédit sur 2 semaines de test
        sample = (pred.filter((F.col("ts") >= "2018-03-05") &
                              (F.col("ts") < "2018-03-19"))
                  .select("ts", LABEL, "prediction").orderBy("ts").toPandas())
        if len(sample):
            plt.figure(figsize=(12, 4))
            plt.plot(sample["ts"], sample[LABEL], label="Réel", lw=1)
            plt.plot(sample["ts"], sample["prediction"], label="Prédit", lw=1)
            plt.title(f"Réel vs prédit — {r['modele']} ({sc}) — 2 semaines de test")
            plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
            plt.savefig(os.path.join(FIGURES_DIR, f"10_reel_vs_predit_{sc}.png"), dpi=110)
            plt.close()

        # 2) erreur absolue moyenne par heure
        err = (pred.withColumn("abs_err", F.abs(F.col(LABEL) - F.col("prediction")))
               .groupBy("hour").agg(F.avg("abs_err").alias("mae"))
               .orderBy("hour").toPandas())
        plt.figure(figsize=(8, 4))
        plt.bar(err["hour"], err["mae"])
        plt.xlabel("Heure"); plt.ylabel("MAE")
        plt.title(f"Erreur moyenne par heure — {r['modele']} ({sc})")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, f"11_erreur_par_heure_{sc}.png"), dpi=110)
        plt.close()

        # 3) importance des variables (modèles à base d'arbres)
        model_stage = fitted.stages[-1]
        if hasattr(model_stage, "featureImportances"):
            attrs = pred.schema["features"].metadata["ml_attr"]["attrs"]
            names = sorted([a for grp in attrs.values() for a in grp],
                           key=lambda a: a["idx"])
            imp = pd.DataFrame({"variable": [a["name"] for a in names],
                                "importance": model_stage.featureImportances.toArray()})
            imp = imp.sort_values("importance", ascending=False).head(15)
            imp.to_csv(os.path.join(OUTPUTS_DIR, f"importance_variables_{sc}.csv"),
                       index=False)
            plt.figure(figsize=(8, 5))
            plt.barh(imp["variable"][::-1], imp["importance"][::-1])
            plt.title(f"Importance des variables — {r['modele']} ({sc})")
            plt.tight_layout()
            plt.savefig(os.path.join(FIGURES_DIR, f"12_importance_{sc}.png"), dpi=110)
            plt.close()

    print(f"\nGraphiques enregistrés dans {FIGURES_DIR}")
    spark.stop()


if __name__ == "__main__":
    main()
