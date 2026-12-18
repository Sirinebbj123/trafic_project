@echo off
REM Exécute tout le projet d'un coup (Windows)
cd /d %~dp0

echo ===== 1. Exploration =====
python src\01_exploration.py || goto :err
echo ===== 2. Preparation =====
python src\02_preparation.py || goto :err
echo ===== 3. Prediction du volume =====
python src\03_prediction.py || goto :err
echo ===== 4. Congestion =====
python src\04_congestion.py || goto :err
echo ===== 5. Streaming (simulation) =====
python src\05_stream_producer.py --reset --delay 0 --max-files 30 || goto :err
python src\06_streaming.py --once || goto :err
python src\07_bilan_streaming.py || goto :err

echo Termine. Resultats dans outputs\ et outputs\figures\
goto :eof
:err
echo ERREUR - voir le message ci-dessus.
exit /b 1
