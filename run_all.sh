#!/usr/bin/env bash
# Exécute tout le projet d'un coup (Linux / macOS / WSL / Colab)
set -e
cd "$(dirname "$0")"

echo "===== 1. Exploration ====="
python src/01_exploration.py

echo "===== 2. Préparation ====="
python src/02_preparation.py

echo "===== 3. Prédiction du volume ====="
python src/03_prediction.py

echo "===== 4. Congestion ====="
python src/04_congestion.py

echo "===== 5. Streaming (simulation) ====="
python src/05_stream_producer.py --reset --delay 0 --max-files 30
python src/06_streaming.py --once
python src/07_bilan_streaming.py

echo "Terminé. Résultats dans outputs/ et outputs/figures/"
