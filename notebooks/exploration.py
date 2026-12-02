"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. IMPORTATION DU DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "netflix_titles.csv"

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    encoding="utf-8"
)

print("IMPORTATION REUSSIE !")

# ==========================================
# 2. APERCU DES DONNEES
# ==========================================

print("\nAPERÇU DES DONNEES")
print(df.head())

# ==========================================
# 3. DIMENSIONS DU DATASET
# ==========================================

print("\nDIMENSIONS DU DATASET")
print(df.shape)

# ==========================================
# 4. INFORMATIONS GENERALES
# ==========================================

print("\nINFORMATIONS GENERALES")
df.info()

# ==========================================
# 5. VALEURS MANQUANTES
# ==========================================

print("\nVALEURS MANQUANTES")
print(df.isnull().sum())

# ==========================================
# 6. DETECTION DES DOUBLONS
# ==========================================

print("\nNOMBRE DE DOUBLONS")
print(df.duplicated().sum())

# ==========================================
# 7. REPARTITION FILMS / SERIES
# ==========================================

print("\nREPARTITION DES CONTENUS")
print(df["type"].value_counts())


print("\nTous les TV Show avec les Titres")
print(df[df["type"] == "TV Show"]["title"])

"""

from pathlib import Path
import pandas as pd

# Éviter que la console PyCharm tronque les colonnes avec "..."
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "netflix_titles.csv"

df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8")

# 1. Isoler les lignes dont le 'type' n'est ni Movie ni TV Show
anomalies_type = df[~df["type"].isin(["Movie", "TV Show"])]
print("=== 1. LIGNES AVEC UN 'type' ANORMAL ===")
print(anomalies_type[["show_id", "type", "title", "director", "release_year"]])

# 2. Afficher la ligne d'avant et celle d'après pour voir d'où vient le décalage
print("\n=== 2. CONTEXTE AUTOUR DES LIGNES ANORMALES ===")
for idx in anomalies_type.index:
    debut = max(0, idx - 1)
    fin = min(len(df) - 1, idx + 1)
    print(f"\n--- Autour de l'index {idx} ---")
    print(df.loc[debut:fin, ["show_id", "type", "title", "director", "release_year", "duration"]])

# 3. Trouver ce qui empêche 'release_year' d'être un entier
est_annee = df["release_year"].astype("string").fillna("").str.strip().str.isdigit()
print("\n=== 3. VALEURS NON NUMERIQUES DANS 'release_year' ===")
print(df[~est_annee][["show_id", "type", "title", "release_year"]])

# 4. Vérifier la colonne 'rating' et les durées manquantes
print("\n=== 4. REPARTITION DES 'rating' ===")
print(df["rating"].value_counts(dropna=False))

print("\n=== 5. LIGNES AVEC 'duration' MANQUANTE ===")
print(df[df["duration"].isna()][["show_id", "type", "title", "rating", "duration"]])
