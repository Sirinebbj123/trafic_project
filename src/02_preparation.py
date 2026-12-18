from pyspark.sql import functions as F, Window

from common import (get_spark, ensure_dirs, add_time_features, save_json,
                    congestion_level_col, RAW_CSV, RAW_SCHEMA, CLEAN_PATH,
                    HOLIDAYS_PATH, THRESHOLDS_PATH, SPLIT_DATE, CONGESTION_LABELS)

# ordre de sévérité de la météo (plus petit = plus sévère)
SEVERITY = ["Thunderstorm", "Snow", "Squall", "Rain", "Drizzle", "Fog",
            "Mist", "Haze", "Smoke", "Clouds", "Clear"]


def main():
    ensure_dirs()
    spark = get_spark("02_Preparation")

    raw = (spark.read.csv(RAW_CSV, header=True, schema=RAW_SCHEMA)
           .withColumn("ts", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss")))
    n_raw = raw.count()
    print(f"Lignes brutes : {n_raw}")

    # ---- 1. Une ligne par heure (météo la plus sévère) ----
    sev_map = F.create_map(*[x for i, w in enumerate(SEVERITY)
                             for x in (F.lit(w), F.lit(i))])
    w = Window.partitionBy("ts").orderBy(
        F.coalesce(sev_map[F.col("weather_main")], F.lit(99)),
        "weather_description")
    df = (raw.withColumn("rn", F.row_number().over(w))
             .filter("rn = 1").drop("rn"))
    n_dedup = df.count()
    print(f"Après suppression des doublons d'heure : {n_dedup} "
          f"({n_raw - n_dedup} lignes retirées)")

    # ---- 2. Température aberrante -> moyenne mois x heure ----
    df = df.withColumn("temp", F.when(F.col("temp") <= 0, None).otherwise(F.col("temp")))
    w_mh = Window.partitionBy(F.month("ts"), F.hour("ts"))
    df = df.withColumn("temp", F.coalesce("temp", F.avg("temp").over(w_mh)))

    # ---- 3. Pluie aberrante -> 0 ----
    df = df.withColumn("rain_1h", F.when(F.col("rain_1h") > 100, 0.0)
                                   .otherwise(F.col("rain_1h")))
    df = df.fillna({"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 0,
                    "weather_main": "Unknown"})

    # ---- 4. Jours fériés propagés à toute la journée ----
    holidays = (df.filter((F.col("holiday").isNotNull()) &
                          (F.col("holiday") != "None"))
                  .select(F.to_date("ts").alias("date"),
                          F.col("holiday").alias("holiday_name"))
                  .dropDuplicates(["date"]))
    holidays.write.mode("overwrite").parquet(HOLIDAYS_PATH)
    print(f"Jours fériés trouvés : {holidays.count()} "
          f"(table enregistrée pour le streaming)")

    df = (df.withColumn("date", F.to_date("ts"))
            .join(F.broadcast(holidays), "date", "left")
            .withColumn("is_holiday", F.col("holiday_name").isNotNull().cast("int"))
            .drop("holiday"))

    # ---- 5. Variables calendaires ----
    df = add_time_features(df)

    # ---- 6. Variables de retard par auto-jointure ----
    base = df.select("ts", "traffic_volume")
    for name, hours in [("lag_1h", 1), ("lag_24h", 24), ("lag_168h", 168)]:
        shifted = base.select(
            (F.col("ts") + F.expr(f"INTERVAL {hours} HOURS")).alias("ts"),
            F.col("traffic_volume").alias(name))
        df = df.join(shifted, "ts", "left")

    # ---- 7. Seuils de congestion calculés sur le train ----
    train = df.filter(F.col("ts") < SPLIT_DATE)
    q40, q80 = train.approxQuantile("traffic_volume", [0.40, 0.80], 0.001)
    thresholds = {"seuil_dense": q40, "seuil_congestion": q80,
                  "methode": "quantiles 40% et 80% du volume (periode train)",
                  "labels": CONGESTION_LABELS}
    save_json(thresholds, THRESHOLDS_PATH)
    print(f"Seuils de congestion : Fluide < {q40:.0f} <= Dense < {q80:.0f} "
          f"<= Congestionné")

    df = df.withColumn("congestion_level",
                       congestion_level_col(F.col("traffic_volume"), thresholds))
    labels = F.create_map(*[x for i, l in enumerate(CONGESTION_LABELS)
                            for x in (F.lit(i), F.lit(l))])
    df = df.withColumn("congestion_label", labels[F.col("congestion_level")])

    df = df.orderBy("ts")
    df.write.mode("overwrite").parquet(CLEAN_PATH)

    clean = spark.read.parquet(CLEAN_PATH)
    print(f"\nDonnées propres enregistrées : {CLEAN_PATH}")
    print(f"Lignes : {clean.count()}")
    clean.select("ts", "traffic_volume", "temp_c", "weather_main", "hour",
                 "is_holiday", "lag_1h", "lag_24h", "congestion_label") \
        .orderBy("ts").show(8)
    print("Répartition des niveaux de congestion :")
    clean.groupBy("congestion_label").count().orderBy("congestion_label").show()
    print("Lags manquants (heures précédentes absentes) :")
    clean.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                  for c in ["lag_1h", "lag_24h", "lag_168h"]]).show()
    spark.stop()


if __name__ == "__main__":
    main()
