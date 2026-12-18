"""
ÉTAPE 5a — Simulateur de flux temps réel (producteur)

Simule l'arrivée continue de nouvelles observations : il prend les données de la
période de test (après 2017-07-01) dans le CSV brut et les dépose petit à petit
dans le dossier stream/input/, un fichier CSV par paquet d'heures.
Spark Structured Streaming (06_streaming.py) surveille ce dossier.

Ce script n'utilise pas Spark : c'est seulement un "capteur" simulé.

Commandes :
  python src/05_stream_producer.py                     # 1 fichier = 24 h, toutes les 5 s, 30 fichiers
  python src/05_stream_producer.py --hours 6 --delay 3 --max-files 60
  python src/05_stream_producer.py --reset             # vide stream/ avant de commencer
"""
import argparse
import os
import shutil
import time

import pandas as pd

from common import RAW_CSV, STREAM_INPUT, STREAM_OUTPUT, STREAM_CHECKPOINT, SPLIT_DATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=SPLIT_DATE, help="date de début du flux")
    ap.add_argument("--hours", type=int, default=24, help="heures par fichier")
    ap.add_argument("--delay", type=float, default=5.0, help="secondes entre fichiers")
    ap.add_argument("--max-files", type=int, default=30, help="nombre de fichiers")
    ap.add_argument("--reset", action="store_true",
                    help="vider stream/input, stream/output et le checkpoint")
    args = ap.parse_args()

    if args.reset:
        for d in [STREAM_INPUT, STREAM_OUTPUT, STREAM_CHECKPOINT]:
            shutil.rmtree(d, ignore_errors=True)
        print("Dossiers stream/ vidés.")
    os.makedirs(STREAM_INPUT, exist_ok=True)

    df = pd.read_csv(RAW_CSV)
    df["ts"] = pd.to_datetime(df["date_time"])
    df = df[df["ts"] >= args.start].sort_values("ts")
    if df.empty:
        print("Aucune donnée après", args.start); return

    df["bucket"] = ((df["ts"] - df["ts"].min()).dt.total_seconds()
                    // (3600 * args.hours)).astype(int)
    buckets = sorted(df["bucket"].unique())[: args.max_files]
    print(f"Envoi de {len(buckets)} fichiers ({args.hours} h chacun), "
          f"un toutes les {args.delay} s -> {STREAM_INPUT}")

    for i, b in enumerate(buckets, 1):
        part = df[df["bucket"] == b].drop(columns=["ts", "bucket"])
        first = pd.to_datetime(part["date_time"].iloc[0]).strftime("%Y%m%d_%H%M")
        name = f"traffic_{first}.csv"      # nom unique = date du 1er relevé
        tmp = os.path.join(STREAM_INPUT, "." + name + ".tmp")
        part.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(STREAM_INPUT, name))   # écriture atomique
        print(f"  [{i}/{len(buckets)}] {name} : {len(part)} lignes "
              f"({part['date_time'].iloc[0]} -> {part['date_time'].iloc[-1]})")
        if i < len(buckets):
            time.sleep(args.delay)
    print("Producteur terminé.")


if __name__ == "__main__":
    main()
