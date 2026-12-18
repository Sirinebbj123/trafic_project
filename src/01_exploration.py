
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from common import (get_spark, ensure_dirs, add_time_features, save_json,
                    RAW_CSV, RAW_SCHEMA, FIGURES_DIR, OUTPUTS_DIR)


def savefig(name):
    path = os.path.join(FIGURES_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()
    print(f"   -> figure enregistrée : {path}")


def main():
    ensure_dirs()
    spark = get_spark("01_Exploration")

    df = spark.read.csv(RAW_CSV, header=True, schema=RAW_SCHEMA)
    df = df.withColumn("ts", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss"))
    df.cache()

    print("\n=== 1. Schéma ===")
    df.printSchema()

    n = df.count()
    print(f"=== 2. Nombre d'observations : {n}")
    df.show(5, truncate=False)

    print("=== 3. Statistiques descriptives ===")
    df.select("temp", "rain_1h", "snow_1h", "clouds_all",
              "traffic_volume").describe().show()

    print("=== 4. Valeurs manquantes par colonne ===")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
               for c in df.columns]).show()

    n_unique_ts = df.select("date_time").distinct().count()
    n_dup = n - n_unique_ts
    print(f"=== 5. Horodatages en double : {n_dup} lignes "
          f"({n_unique_ts} heures uniques)")
    print("   (une même heure peut avoir plusieurs descriptions météo)")

    min_ts, max_ts = df.agg(F.min("ts"), F.max("ts")).first()
    expected_hours = int((max_ts - min_ts).total_seconds() // 3600) + 1
    print(f"=== 6. Période : {min_ts} -> {max_ts}")
    print(f"   heures attendues : {expected_hours}, heures présentes : "
          f"{n_unique_ts}, heures manquantes : {expected_hours - n_unique_ts}")

    print("=== 7. Valeurs aberrantes ===")
    n_temp0 = df.filter(F.col("temp") <= 0).count()
    n_rain = df.filter(F.col("rain_1h") > 100).count()
    n_vol0 = df.filter(F.col("traffic_volume") == 0).count()
    print(f"   température = 0 K : {n_temp0}")
    print(f"   pluie > 100 mm/h  : {n_rain}")
    print(f"   volume = 0        : {n_vol0}")

    print("=== 8. Jours fériés (colonne 'holiday') ===")
    df.groupBy("holiday").count().orderBy(F.desc("count")).show(truncate=False)
    print("   Remarque : le nom du jour férié n'apparaît que sur la ligne de "
          "minuit -> à propager à toute la journée (étape 2).")

    print("=== 9. Conditions météo ===")
    df.groupBy("weather_main").agg(F.count("*").alias("n"),
                                   F.round(F.avg("traffic_volume")).alias("trafic_moyen")) \
      .orderBy(F.desc("n")).show()

    # ---------------- Analyses temporelles ----------------
    feat = add_time_features(df)

    by_hour = (feat.groupBy("hour", "is_weekend")
               .agg(F.avg("traffic_volume").alias("avg")).orderBy("hour")
               .toPandas())
    plt.figure(figsize=(9, 4.5))
    for wk, lab in [(0, "Semaine"), (1, "Week-end")]:
        sub = by_hour[by_hour.is_weekend == wk]
        plt.plot(sub["hour"], sub["avg"], marker="o", label=lab)
    plt.xlabel("Heure"); plt.ylabel("Volume moyen (véh./h)")
    plt.title("Trafic moyen par heure"); plt.legend(); plt.grid(alpha=.3)
    savefig("01_trafic_par_heure.png")

    by_dow = (feat.groupBy("day_of_week").agg(F.avg("traffic_volume").alias("avg"))
              .orderBy("day_of_week").toPandas())
    jours = ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"]
    plt.figure(figsize=(7, 4))
    plt.bar([jours[d - 1] for d in by_dow["day_of_week"]], by_dow["avg"])
    plt.ylabel("Volume moyen"); plt.title("Trafic moyen par jour de la semaine")
    savefig("02_trafic_par_jour.png")

    by_month = (feat.groupBy("month").agg(F.avg("traffic_volume").alias("avg"))
                .orderBy("month").toPandas())
    plt.figure(figsize=(7, 4))
    plt.bar(by_month["month"], by_month["avg"])
    plt.xlabel("Mois"); plt.ylabel("Volume moyen"); plt.title("Trafic moyen par mois")
    savefig("03_trafic_par_mois.png")

    by_weather = (feat.groupBy("weather_main").agg(F.avg("traffic_volume").alias("avg"))
                  .orderBy("avg").toPandas())
    plt.figure(figsize=(8, 4.5))
    plt.barh(by_weather["weather_main"], by_weather["avg"])
    plt.xlabel("Volume moyen"); plt.title("Trafic moyen selon la météo")
    savefig("04_trafic_par_meteo.png")

    hist = feat.select("traffic_volume").sample(0.5, seed=42).toPandas()
    plt.figure(figsize=(7, 4))
    plt.hist(hist["traffic_volume"], bins=50)
    plt.xlabel("Volume horaire"); plt.ylabel("Nombre d'heures")
    plt.title("Distribution du volume de trafic")
    savefig("05_distribution_volume.png")

    daily = (feat.groupBy(F.to_date("ts").alias("d"))
             .agg(F.sum("traffic_volume").alias("total")).orderBy("d").toPandas())
    plt.figure(figsize=(11, 4))
    plt.plot(daily["d"], daily["total"], lw=.6)
    plt.ylabel("Véhicules / jour"); plt.title("Trafic journalier dans le temps "
                                             "(les trous = données manquantes)")
    savefig("06_trafic_journalier.png")

    print("=== 10. Corrélations avec le volume ===")
    corrs = {}
    for c in ["temp", "rain_1h", "snow_1h", "clouds_all", "hour"]:
        corrs[c] = round(feat.filter(F.col("temp") > 0)
                         .stat.corr(c, "traffic_volume"), 4)
        print(f"   corr({c}, traffic_volume) = {corrs[c]}")

    stats = df.agg(F.avg("traffic_volume"), F.stddev("traffic_volume"),
                   F.min("traffic_volume"), F.max("traffic_volume")).first()
    summary = {
        "n_observations": n, "heures_uniques": n_unique_ts,
        "doublons_horodatage": n_dup, "debut": str(min_ts), "fin": str(max_ts),
        "heures_manquantes": expected_hours - n_unique_ts,
        "temp_zero_kelvin": n_temp0, "pluie_aberrante": n_rain,
        "volume_moyen": round(stats[0], 1), "volume_ecart_type": round(stats[1], 1),
        "volume_min": stats[2], "volume_max": stats[3], "correlations": corrs,
    }
    save_json(summary, os.path.join(OUTPUTS_DIR, "eda_summary.json"))
    print("\nRésumé enregistré dans outputs/eda_summary.json")
    spark.stop()


if __name__ == "__main__":
    main()
