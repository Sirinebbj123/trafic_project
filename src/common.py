
import os
import sys
import json
import time

# Spark doit utiliser le même Python que celui qui lance le script (celui du venv).
# Sans ça, sous Windows, Spark cherche "python3" et échoue.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# Tout le projet travaille en UTC pour éviter les décalages d'heure
# entre Python, Spark et la JVM (les heures du dataset sont en heure locale CST).
os.environ["TZ"] = "UTC"
if hasattr(time, "tzset"):
    time.tzset()

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (StructType, StructField, StringType,
                               DoubleType, IntegerType)

# --------------------------------------------------------------------------
# Chemins (tous relatifs à la racine du projet)
# --------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(ROOT, "data", "Metro_Interstate_Traffic_Volume.csv")
CLEAN_PATH = os.path.join(ROOT, "data", "processed", "traffic_clean.parquet")
HOLIDAYS_PATH = os.path.join(ROOT, "data", "processed", "holidays.parquet")
THRESHOLDS_PATH = os.path.join(ROOT, "outputs", "congestion_thresholds.json")
MODELS_DIR = os.path.join(ROOT, "models")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
FIGURES_DIR = os.path.join(ROOT, "outputs", "figures")
STREAM_INPUT = os.path.join(ROOT, "stream", "input")
STREAM_OUTPUT = os.path.join(ROOT, "stream", "output")
STREAM_CHECKPOINT = os.path.join(ROOT, "stream", "checkpoint")

# Date de coupure train / test (découpage CHRONOLOGIQUE, jamais aléatoire)
SPLIT_DATE = "2017-07-01"

# Libellés des niveaux de congestion (index 0, 1, 2)
CONGESTION_LABELS = ["Fluide", "Dense", "Congestionné"]

# Schéma explicite du fichier brut (obligatoire pour le streaming)
RAW_SCHEMA = StructType([
    StructField("holiday", StringType()),
    StructField("temp", DoubleType()),
    StructField("rain_1h", DoubleType()),
    StructField("snow_1h", DoubleType()),
    StructField("clouds_all", IntegerType()),
    StructField("weather_main", StringType()),
    StructField("weather_description", StringType()),
    StructField("date_time", StringType()),
    StructField("traffic_volume", IntegerType()),
])

# Variables utilisées par les modèles
CALENDAR_FEATURES = ["hour", "day_of_week", "month", "is_weekend",
                     "is_holiday", "is_rush_hour", "hour_sin", "hour_cos"]
WEATHER_FEATURES = ["temp_c", "rain_1h", "snow_1h", "clouds_all"]
LAG_FEATURES = ["lag_1h", "lag_24h", "lag_168h"]


def get_spark(app_name="TrafficProject"):
    """Crée (ou récupère) une session Spark locale."""
    spark = (SparkSession.builder
             .appName(app_name)
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.driver.memory", "2g")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.driver.extraJavaOptions", "-Duser.timezone=UTC")
             .config("spark.executor.extraJavaOptions", "-Duser.timezone=UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def ensure_dirs():
    for d in [os.path.dirname(CLEAN_PATH), MODELS_DIR, OUTPUTS_DIR,
              FIGURES_DIR, STREAM_INPUT, STREAM_OUTPUT]:
        os.makedirs(d, exist_ok=True)


def add_time_features(df):
    """
    Variables calendaires calculées ligne par ligne (sans fenêtre),
    donc utilisables à la fois en batch ET en streaming.
    Le DataFrame doit contenir une colonne 'ts' (timestamp).
    """
    return (df
            .withColumn("hour", F.hour("ts"))
            .withColumn("day_of_week", F.dayofweek("ts"))      # 1 = dimanche
            .withColumn("month", F.month("ts"))
            .withColumn("year", F.year("ts"))
            .withColumn("is_weekend",
                        F.col("day_of_week").isin(1, 7).cast("int"))
            .withColumn("is_rush_hour",
                        (((F.col("hour").between(6, 9)) |
                          (F.col("hour").between(15, 18))) &
                         (F.col("is_weekend") == 0)).cast("int"))
            # encodage cyclique de l'heure : 23h et 0h sont proches
            .withColumn("hour_sin", F.sin(2 * 3.14159265 * F.col("hour") / 24))
            .withColumn("hour_cos", F.cos(2 * 3.14159265 * F.col("hour") / 24))
            .withColumn("temp_c", F.round(F.col("temp") - 273.15, 2)))


def congestion_level_col(volume_col, thresholds):
    """Transforme un volume en niveau 0 / 1 / 2 selon les seuils."""
    low, high = thresholds["seuil_dense"], thresholds["seuil_congestion"]
    return (F.when(volume_col < low, 0)
             .when(volume_col < high, 1)
             .otherwise(2))


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)