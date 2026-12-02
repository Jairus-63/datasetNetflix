from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "netflix_titles.csv"
CLEAN_PATH = BASE_DIR / "data" / "netflix_cleaned.csv"

# ==========================================
# 1. IMPORTATION DU CSV BRUT
# ==========================================
df = pd.read_csv(RAW_PATH, sep=";", encoding="utf-8")

# ==========================================
# 2. REPARATION DES LIGNES COUPEES (s8202 et s8420)
# ==========================================
lignes_cassees = df.index[~df["type"].isin(["Movie", "TV Show"])].tolist()
nb_cols = len(df.columns)

for idx in lignes_cassees:
    prev = idx - 1
    # Dernière colonne non vide de la ligne précédente (ex: col 11 pour s8202, col 2 pour s8420)
    cols_remplies = [c for c in range(nb_cols) if pd.notna(df.iloc[prev, c])]
    last_col = cols_remplies[-1]

    # Recoller le morceau de texte coupé (stocké par erreur dans la colonne 0)
    morceau = str(df.iloc[idx, 0]).strip()
    texte_complet = f"{df.iloc[prev, last_col]} {morceau}".strip()

    # Retirer un éventuel guillemet orphelin en fin de texte
    if texte_complet.count('"') == 1 and texte_complet.endswith('"'):
        texte_complet = texte_complet[:-1].strip()

    df.iloc[prev, last_col] = texte_complet

    # Décaler les colonnes restantes de la ligne cassée vers la ligne précédente
    for offset in range(1, nb_cols - last_col):
        val = df.iloc[idx, offset]
        if pd.notna(val):
            df.iloc[prev, last_col + offset] = val

# Supprimer les 2 lignes cassées maintenant que leur contenu est rapatrié
df = df.drop(index=lignes_cassees).reset_index(drop=True)

# ==========================================
# 3. CORRECTION DU DECALAGE LOUIS C.K. (rating -> duration)
# ==========================================
masque_duree_dans_rating = df["duration"].isna() & df["rating"].str.contains("min", na=False)
df.loc[masque_duree_dans_rating, "duration"] = df.loc[masque_duree_dans_rating, "rating"]
df.loc[masque_duree_dans_rating, "rating"] = np.nan

# ==========================================
# 4. DOUBLONS ET NETTOYAGE TEXTUEL
# ==========================================
df = df.drop_duplicates(subset="show_id").copy()

for col in df.columns:
    if pd.api.types.is_string_dtype(df[col]):
        df[col] = df[col].str.strip()

# ==========================================
# 5. TYPAGE DES DATES ET ANNEES
# ==========================================
df["release_year"] = pd.to_numeric(df["release_year"], errors="raise").astype("int64")
df["date_added"] = pd.to_datetime(df["date_added"], format="mixed", errors="coerce")

df["year_added"] = df["date_added"].dt.year.astype("Int64")
df["month_added"] = df["date_added"].dt.month.astype("Int64")

# ==========================================
# 6. GESTION DES VALEURS MANQUANTES
# ==========================================
for col in ["director", "cast", "country", "rating"]:
    df[col] = df[col].fillna("Unknown")

# ==========================================
# 7. EXTRACTION DES VARIABLES ANALYTIQUES
# ==========================================
duree_numerique = pd.to_numeric(
    df["duration"].str.extract(r"(\d+)")[0],
    errors="coerce"
).astype("Int64")

df["duration_minutes"] = duree_numerique.where(df["type"] == "Movie")
df["seasons"] = duree_numerique.where(df["type"] == "TV Show")

# ==========================================
# 8. EXPORT DU DATASET NETTOYE
# ==========================================
df.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")
print(f"Dataset nettoyé sauvegardé dans : {CLEAN_PATH}\n")

# ==========================================
# 9. CONTROLE QUALITE FINAL
# ==========================================
print("=== DIMENSIONS ===")
print(df.shape)

print("\n=== VERIFICATION DES LIGNES REPAREES ===")
ids_verif = ["s5542", "s5795", "s5814", "s8202", "s8420"]
print(df.loc[df["show_id"].isin(ids_verif), ["show_id", "type", "title", "director", "release_year", "rating", "duration"]])

print("\n=== TYPES DES COLONNES ===")
print(df.dtypes)

print("\n=== VALEURS MANQUANTES APRES NETTOYAGE ===")
print(df.isnull().sum())

print("\n=== REPARTITION FINALE DES TYPES ===")
print(df["type"].value_counts())