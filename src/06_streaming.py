"""
ÉTAPE 5b — Traitement en continu avec Spark Structured Streaming

Pour chaque nouveau fichier déposé dans stream/input/ :
  1. lecture avec un schéma fixe (obligatoire en streaming)
  2. nettoyage (température 0 K, pluie aberrante, valeurs manquantes)
  3. jointure stream-statique avec la table des jours fériés
  4. calcul des variables calendaires
  5. prédiction du volume (modèle de régression "sans_lags")
  6. prédiction du niveau de congestion (classifieur "sans_lags")
  7. comparaison avec le niveau réellement observé -> ALERTES
Sorties :
  - foreachBatch : résumé de chaque micro-batch + alertes dans la console,
                   résultats ajoutés en Parquet dans stream/output/predictions
  - agrégation par fenêtre glissante de 6 h (avec watermark) dans la console

Commandes :
  python src/06_streaming.py                 # tourne jusqu'à Ctrl+C (ou --timeout)
  python src/06_streaming.py --timeout 180   # s'arrête après 180 s
  python src/06_streaming.py --once          # traite les fichiers déjà présents puis s'arrête
"""
import argparse
import os

from pyspark.sql import functions as F
from pyspark.ml import PipelineModel

from common import (get_spark, add_time_features, load_json, congestion_level_col,
                    RAW_SCHEMA, STREAM_INPUT, STREAM_OUTPUT, STREAM_CHECKPOINT,
                    HOLIDAYS_PATH, MODELS_DIR, THRESHOLDS_PATH, CONGESTION_LABELS)

PRED_PATH = os.path.join(STREAM_OUTPUT, "predictions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    spark = get_spark("06_Streaming")
    os.makedirs(STREAM_INPUT, exist_ok=True)
    thresholds = load_json(THRESHOLDS_PATH)

    reg_model = PipelineModel.load(os.path.join(MODELS_DIR, "regression_sans_lags"))
    clf_model = PipelineModel.load(os.path.join(MODELS_DIR, "congestion_rf_sans_lags"))
    holidays = spark.read.parquet(HOLIDAYS_PATH)           # table statique

    # ---- 1. Source streaming ----
    stream = (spark.readStream
              .schema(RAW_SCHEMA)
              .option("header", True)
              .option("maxFilesPerTrigger", 1)              # 1 fichier par micro-batch
              .csv(STREAM_INPUT))

    # ---- 2-4. Nettoyage + enrichissement ----
    df = (stream
          .withColumn("ts", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss"))
          .dropDuplicates(["ts"])   # sans watermark ici : dédoublonnage dans le batch
          .withColumn("temp", F.when(F.col("temp") <= 0, None).otherwise(F.col("temp")))
          .withColumn("rain_1h", F.when(F.col("rain_1h") > 100, 0.0)
                                  .otherwise(F.col("rain_1h")))
          .fillna({"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 0,
                   "weather_main": "Unknown", "temp": 280.0})
          .withColumn("date", F.to_date("ts"))
          .join(F.broadcast(holidays), "date", "left")
          .withColumn("is_holiday", F.col("holiday_name").isNotNull().cast("int")))
    df = add_time_features(df)

    # ---- 5. Prédiction du volume ----
    df = reg_model.transform(df)
    df = (df.withColumnRenamed("prediction", "volume_predit")
            .drop("weather_idx", "weather_vec", "features"))

    # ---- 6. Prédiction du niveau ----
    df = clf_model.transform(df)
    labels = F.create_map(*[x for i, l in enumerate(CONGESTION_LABELS)
                            for x in (F.lit(i), F.lit(l))])
    df = (df.withColumn("niveau_predit", F.col("prediction").cast("int"))
            .withColumn("niveau_observe",
                        congestion_level_col(F.col("traffic_volume"), thresholds))
            .withColumn("label_predit", labels[F.col("niveau_predit")])
            .withColumn("label_observe", labels[F.col("niveau_observe")])
            .withColumn("alerte",
                        F.when((F.col("niveau_observe") == 2) &
                               (F.col("niveau_predit") == 2), "CONGESTION (prévue)")
                         .when(F.col("niveau_observe") == 2, "CONGESTION NON PRÉVUE")
                         .when((F.col("niveau_observe") > F.col("niveau_predit")),
                               "PLUS DENSE QUE PRÉVU")
                         .otherwise(None)))

    result = df.select("ts", "traffic_volume",
                       F.round("volume_predit").alias("volume_predit"),
                       "niveau_observe", "niveau_predit", "label_observe",
                       "label_predit", "alerte", "weather_main", "temp_c",
                       "is_holiday")

    # ---- 7a. Sortie foreachBatch : résumé + alertes + Parquet ----
    def process_batch(batch_df, batch_id):
        batch_df = batch_df.cache()
        n = batch_df.count()
        if n == 0:
            batch_df.unpersist(); return
        s = batch_df.agg(F.min("ts"), F.max("ts"),
                         F.avg(F.abs(F.col("traffic_volume") - F.col("volume_predit"))),
                         F.avg((F.col("niveau_observe") == F.col("niveau_predit"))
                               .cast("int")),
                         F.sum((F.col("niveau_observe") == 2).cast("int"))).first()
        print("\n" + "=" * 78)
        print(f"MICRO-BATCH {batch_id} | {n} heures | {s[0]} -> {s[1]}")
        print(f"  MAE du volume prédit : {s[2]:.0f} véh./h | "
              f"niveau correct : {100 * s[3]:.1f} % | heures congestionnées : {s[4]}")
        alerts = batch_df.filter(F.col("alerte").isNotNull()).orderBy("ts")
        n_al = alerts.count()
        if n_al:
            print(f"  ⚠ {n_al} alerte(s) :")
            alerts.select("ts", "traffic_volume", "volume_predit", "label_observe",
                          "label_predit", "alerte", "weather_main") \
                  .show(10, truncate=False)
        batch_df.write.mode("append").parquet(PRED_PATH)
        batch_df.unpersist()

    trig = {"availableNow": True} if args.once else {"processingTime": "3 seconds"}

    q1 = (result.writeStream
          .foreachBatch(process_batch)
          .option("checkpointLocation", os.path.join(STREAM_CHECKPOINT, "predictions"))
          .trigger(**trig)
          .start())

    # ---- 7b. Agrégation par fenêtre de 6 h (event time + watermark) ----
    windowed = (result
                .withWatermark("ts", "1 day")
                .groupBy(F.window("ts", "6 hours"))
                .agg(F.round(F.avg("traffic_volume")).alias("volume_moyen"),
                     F.max("traffic_volume").alias("volume_max"),
                     F.sum((F.col("niveau_observe") == 2).cast("int"))
                      .alias("heures_congestion"),
                     F.round(F.avg(F.abs(F.col("traffic_volume") -
                                         F.col("volume_predit")))).alias("mae")))
    q2 = (windowed.writeStream
          .outputMode("update")
          .format("console")
          .option("truncate", False)
          .option("numRows", 8)
          .option("checkpointLocation", os.path.join(STREAM_CHECKPOINT, "windows"))
          .trigger(**trig)
          .start())

    print(f"Streaming démarré. Surveillance du dossier : {STREAM_INPUT}")
    print("Lancez 05_stream_producer.py dans un autre terminal. Ctrl+C pour arrêter.")
    try:
        if args.once:
            q1.awaitTermination(); q2.awaitTermination()
        else:
            q1.awaitTermination(args.timeout)
    except KeyboardInterrupt:
        pass
    finally:
        for q in (q1, q2):
            if q.isActive:
                q.stop()
        print(f"\nStreaming arrêté. Résultats : {PRED_PATH}")
        spark.stop()


if __name__ == "__main__":
    main()
