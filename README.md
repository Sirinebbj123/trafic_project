# Projet : Prédiction du trafic urbain et détection de la congestion en temps réel

**Outils :** PySpark, Spark ML et Spark Structured Streaming
**Données :** UCI Metro Interstate Traffic Volume (ID 492), autoroute I-94, de 2012 à 2018, 48 204 relevés horaires

---

## 1. Structure du projet

```
projet_trafic/
├── data/
│   └── Metro_Interstate_Traffic_Volume.csv   <- À PLACER ICI (à télécharger)
├── src/
│   ├── common.py               paramètres, chemins, fonctions partagées
│   ├── 01_exploration.py       analyse exploratoire + graphiques
│   ├── 02_preparation.py       nettoyage + variables + niveaux de congestion
│   ├── 03_prediction.py        régression : prédiction du volume
│   ├── 04_congestion.py        classification, K-Means, détection d'anomalies
│   ├── 05_stream_producer.py   simulateur de capteur (envoie des fichiers)
│   ├── 06_streaming.py         Spark Structured Streaming + alertes
│   └── 07_bilan_streaming.py   évaluation des prédictions faites en continu
├── models/                     modèles Spark ML enregistrés (créés automatiquement)
├── outputs/                    résultats JSON/CSV
│   └── figures/                tous les graphiques pour le rapport
├── stream/                     input / output / checkpoint du streaming
├── requirements.txt
├── run_all.sh                  tout exécuter (Linux/Mac/Colab)
└── run_all.bat                 tout exécuter (Windows)
```

---

## 2. Installation

### Prérequis
- **Python 3.9 à 3.12** (3.10 ou 3.11 recommandé)
- **Java 11 ou 17**, indispensable pour Spark. Pour vérifier : `java -version`
  - Si Java n'est pas installé : https://adoptium.net (Temurin 17)

### Commandes

```bash
# 1. Aller dans le dossier du projet
cd projet_trafic

# 2. Créer un environnement virtuel
python -m venv venv
# Linux / Mac :
source venv/bin/activate
# Windows :
venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Vérifier que Spark fonctionne
python -c "from pyspark.sql import SparkSession; print(SparkSession.builder.getOrCreate().range(5).count())"
```
La dernière commande doit afficher `5`.

### Télécharger le dataset
1. Ouvrir https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
2. Cliquer sur **Download**, puis décompresser le fichier `Metro_Interstate_Traffic_Volume.csv.gz`
3. Placer `Metro_Interstate_Traffic_Volume.csv` dans le dossier **`data/`**

Autre méthode, en Python :
```bash
pip install ucimlrepo
python -c "from ucimlrepo import fetch_ucirepo; fetch_ucirepo(id=492).data.original.to_csv('data/Metro_Interstate_Traffic_Volume.csv', index=False)"
```

---

## 3. Exécution étape par étape

Toutes les commandes se lancent **depuis le dossier `projet_trafic/`**.

| # | Commande | Durée approx. | Ce que ça produit |
|---|----------|---------------|-------------------|
| 1 | `python src/01_exploration.py` | ~30 s | statistiques, doublons, valeurs aberrantes, 6 graphiques |
| 2 | `python src/02_preparation.py` | ~40 s | `data/processed/traffic_clean.parquet`, seuils de congestion |
| 3 | `python src/03_prediction.py` | 2-4 min | comparaison de 4 modèles, meilleurs modèles dans `models/` |
| 4 | `python src/04_congestion.py` | 2-3 min | classification, K-Means, anomalies, matrices de confusion |
| 5 | streaming (voir ci-dessous) | 1-3 min | alertes en temps réel |
| 6 | `python src/07_bilan_streaming.py` | ~20 s | qualité des prédictions faites en continu |

Les étapes doivent être exécutées **dans l'ordre** : chacune utilise ce que la précédente a produit.

Option : `python src/03_prediction.py --tune` ajoute une recherche d'hyperparamètres pour le GBT. C'est plus long.

### Étape 5 : le streaming, en 2 terminaux (démonstration temps réel)

**Terminal 1** : démarrer Spark Streaming, qui attend les fichiers :
```bash
python src/06_streaming.py
```
**Terminal 2** : lancer le simulateur de capteur, qui envoie 1 journée toutes les 5 secondes :
```bash
python src/05_stream_producer.py --reset
```
Pour l'ordre : lancez d'abord `05 --reset --max-files 1`, puis `06`, puis à nouveau `05` sans `--reset`. Ou plus simplement, lancez `05 --reset` en premier, puis `06` aussitôt après.

Dans le terminal 1, un résumé s'affiche à chaque micro-batch : MAE, pourcentage de niveaux corrects et liste des alertes (`CONGESTION (prévue)`, `CONGESTION NON PRÉVUE`, `PLUS DENSE QUE PRÉVU`). Un tableau agrégé par **fenêtre de 6 h** s'affiche aussi. `Ctrl+C` pour arrêter.

**Version rapide sans 2 terminaux** :
```bash
python src/05_stream_producer.py --reset --delay 0 --max-files 30
python src/06_streaming.py --once
python src/07_bilan_streaming.py
```

Options du producteur : `--hours 6` (6 h par fichier), `--delay 3` (secondes entre les fichiers), `--max-files 60`, `--start 2018-01-01`.

### Tout exécuter d'un coup
```bash
bash run_all.sh        # Linux / Mac / Colab
run_all.bat            # Windows
```

---

## 4. Ce que fait chaque étape (pour le rapport)

### Étape 1 : Exploration
- Schéma, statistiques descriptives et valeurs manquantes.
- **Doublons d'horodatage** : une même heure apparaît plusieurs fois avec des descriptions météo différentes.
- **Heures manquantes** : il y a un grand trou dans les données entre 2014 et 2015.
- **Valeurs aberrantes** : température à 0 K et pluie supérieure à 9 000 mm/h.
- Le jour férié n'est indiqué que sur la ligne de minuit.
- Graphiques : trafic par heure (semaine / week-end), par jour, par mois, selon la météo, distribution du volume, série journalière.

### Étape 2 : Préparation (choix justifiés)
| Problème | Traitement | Justification |
|---|---|---|
| Doublons d'heure | 1 ligne par heure, on garde la météo la plus sévère | la météo sévère influence le plus le trafic |
| Température 0 K | remplacée par la moyenne mois × heure | erreur de capteur, et supprimer la ligne casserait les lags |
| Pluie aberrante | remplacée par 0 | valeur physiquement impossible |
| Jour férié | propagé à toute la journée | sinon seule l'heure de minuit serait marquée |
| Heure cyclique | `hour_sin`, `hour_cos` | 23 h et 0 h sont proches |
| Lags 1 h / 24 h / 168 h | auto-jointure sur l'horodatage exact | évite de prendre une mauvaise valeur quand il manque des heures |
| Seuils de congestion | quantiles 40 % et 80 %, calculés sur le train | pas de fuite d'information du test |

Niveaux : **Fluide** < Q40 ≤ **Dense** < Q80 ≤ **Congestionné**.

### Étape 3 : Prédiction du volume
- **Découpage chronologique** : train avant le 01/07/2017, test après. Un découpage aléatoire serait une erreur pour une série temporelle.
- **Scénario A, sans lags** (calendrier + météo) : prévision à l'avance. C'est ce modèle qui sert au streaming.
- **Scénario B, avec lags** : prévision de l'heure suivante.
- Modèles comparés : Baseline (moyenne heure × jour), Régression linéaire, Random Forest, GBT.
- Métriques : RMSE, MAE, R². Graphiques réel vs prédit, erreur par heure, importance des variables.

### Étape 4 : Congestion
- **A.** Classification Random Forest du niveau. Métriques : accuracy, F1, rappel de la classe « Congestionné », matrice de confusion.
- **B.** Régression suivie des seuils, pour comparer avec A.
- **C.** K-Means non supervisé avec choix de k par score silhouette, puis croisement avec les niveaux.
- **D.** Détection d'anomalies par score z par rapport au profil normal heure × jour. Exemples : chute due à la neige, pic inhabituel.

### Étape 5 : Structured Streaming
- Source : dossier surveillé, avec un schéma fixe et 1 fichier par micro-batch.
- Nettoyage identique au batch, plus une **jointure stream-statique** avec la table des jours fériés.
- Application des modèles Spark ML enregistrés.
- Sorties : `foreachBatch` (alertes et Parquet) et une **agrégation par fenêtre de 6 h avec watermark**.

---

## 5. Fichiers de résultats à utiliser dans le rapport

| Fichier | Contenu |
|---|---|
| `outputs/eda_summary.json` | chiffres de l'exploration |
| `outputs/resultats_regression.csv` | tableau RMSE / MAE / R² de tous les modèles |
| `outputs/importance_variables_*.csv` | variables les plus utiles |
| `outputs/congestion_thresholds.json` | seuils des niveaux |
| `outputs/resultats_congestion.csv` / `.json` | métriques de classification, K-Means, anomalies |
| `outputs/anomalies.csv` | liste des situations anormales |
| `outputs/bilan_streaming.json` | qualité des prédictions en continu |
| `outputs/figures/*.png` | tous les graphiques |

---

## 6. Limites et améliorations (pistes pour la discussion)
- Les données proviennent d'**un seul capteur**, sur une seule direction de l'I-94.
- Les données s'arrêtent en 2018 et contiennent un trou en 2014-2015.
- Il n'y a pas d'information sur les accidents, les travaux ou les événements, qui expliquent une partie des anomalies.
- Le volume seul ne mesure pas directement la congestion : la vitesse et le taux d'occupation de la route seraient plus précis.
- Le modèle de streaming n'utilise pas les lags. On pourrait les ajouter avec un état (`applyInPandasWithState`) ou une source Kafka.
- Améliorations possibles : validation croisée temporelle, modèles de séries temporelles (Prophet, LSTM), réentraînement périodique, tableau de bord temps réel.

---

## 7. Problèmes fréquents

| Erreur | Solution |
|---|---|
| `JAVA_HOME is not set` / `Java gateway process exited` | installer Java 17 et définir `JAVA_HOME` |
| Windows : `HADOOP_HOME and hadoop.home.dir are unset` / erreur `winutils` | télécharger `winutils.exe` + `hadoop.dll` (Hadoop 3.3), les mettre dans `C:\hadoop\bin`, puis `setx HADOOP_HOME C:\hadoop` et ajouter `C:\hadoop\bin` au PATH. **Ou utiliser WSL / Google Colab.** |
| `Path does not exist: data/Metro_Interstate_Traffic_Volume.csv` | le CSV n'est pas dans `data/` ou n'a pas le bon nom |
| `Path does not exist: models/regression_sans_lags` | exécuter d'abord les étapes 3 et 4 |
| Le streaming ne traite rien | lancer `05_stream_producer.py --reset` pour vider l'ancien checkpoint |
| Manque de mémoire | dans `common.py`, passer `spark.driver.memory` à `4g` |

### Utiliser Google Colab (sans rien installer)
```python
!pip install pyspark==3.5.3
# envoyer le dossier projet_trafic.zip dans Colab, puis :
!unzip -q projet_trafic.zip
%cd projet_trafic
!pip install ucimlrepo
!python -c "from ucimlrepo import fetch_ucirepo; fetch_ucirepo(id=492).data.original.to_csv('data/Metro_Interstate_Traffic_Volume.csv', index=False)"
!bash run_all.sh
```
#   t r a f i c _ p r o j e c t  
 