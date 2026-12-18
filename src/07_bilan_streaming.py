"""
ÉTAPE 5c — Bilan du traitement en continu

Lit les résultats écrits par 06_streaming.py (stream/output/predictions) et
calcule la qualité des prédictions faites "en temps réel" :
MAE / RMSE du volume, exactitude des niveaux, nombre d'alertes, graphique.

Commande :  python src/07_bilan_streaming.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from common import (get_spark, save_json, STREAM_OUTPUT, OUTPUTS_DIR, FIGURES_DIR,
                    CONGESTION_LABELS)

PRED_PATH = os.path.join(STREAM_OUTPUT, "predictions")


def main():
    if not os.path.exists(PRED_PATH):
        print("Aucun résultat de streaming : lancez d'abord 05 et 06."); return
    spark = get_spark("07_Bilan")
    df = spark.read.parquet(PRED_PATH).dropDuplicates(["ts"]).cache()
    err = F.col("traffic_volume") - F.col("volume_predit")
    s = df.agg(F.count("*"), F.min("ts"), F.max("ts"),
               F.avg(F.abs(err)), F.sqrt(F.avg(err * err)),
               F.avg((F.col("niveau_observe") == F.col("niveau_predit")).cast("int")),
               F.sum(F.col("alerte").isNotNull().cast("int"))).first()
    bilan = {"heures_traitees": s[0], "debut": str(s[1]), "fin": str(s[2]),
             "mae_volume": round(s[3], 1), "rmse_volume": round(s[4], 1),
             "exactitude_niveau": round(s[5], 4), "nb_alertes": s[6]}
    print("=== Bilan du streaming ===")
    for k, v in bilan.items():
        print(f"  {k:20s}: {v}")

    print("\nMatrice de confusion des niveaux (lignes = observé, colonnes = prédit) :")
    df.groupBy("label_observe").pivot("label_predit", CONGESTION_LABELS).count() \
      .fillna(0).show()
    print("Types d'alertes :")
    df.groupBy("alerte").count().show(truncate=False)

    save_json(bilan, os.path.join(OUTPUTS_DIR, "bilan_streaming.json"))

    pdf = df.select("ts", "traffic_volume", "volume_predit", "niveau_observe") \
            .orderBy("ts").limit(24 * 14).toPandas()
    plt.figure(figsize=(12, 4))
    plt.plot(pdf["ts"], pdf["traffic_volume"], label="Observé (flux)", lw=1)
    plt.plot(pdf["ts"], pdf["volume_predit"], label="Prédit en temps réel", lw=1)
    cong = pdf[pdf["niveau_observe"] == 2]
    plt.scatter(cong["ts"], cong["traffic_volume"], s=8, c="red",
                label="Congestion observée", zorder=3)
    plt.title("Streaming : volume observé vs prédit (premières 2 semaines du flux)")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "30_streaming_reel_vs_predit.png")
    plt.savefig(path, dpi=110); plt.close()
    print(f"Graphique : {path}")
    spark.stop()


if __name__ == "__main__":
    main()
