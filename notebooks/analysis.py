from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 0. CONFIGURATION DES CHEMINS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "netflix_titles.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUT_DIR / "charts"

# Création automatique des dossiers de sortie s'ils n'existent pas
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Palette inspirée de Netflix pour une identité visuelle cohérente
NETFLIX_RED = "#E50914"
NETFLIX_DARK = "#221F1F"
NETFLIX_GRAY = "#737373"

plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


# ==========================================
# 1. CHARGEMENT ET NETTOYAGE FIABLE
# ==========================================
def charger_et_nettoyer(raw_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path, sep=";", encoding="utf-8")

    # Réparation des 2 lignes coupées (s8202 et s8420)
    lignes_cassees = df.index[~df["type"].isin(["Movie", "TV Show"])].tolist()
    nb_cols = len(df.columns)

    for idx in lignes_cassees:
        prev = idx - 1
        cols_remplies = [c for c in range(nb_cols) if pd.notna(df.iloc[prev, c])]
        last_col = cols_remplies[-1]

        morceau = str(df.iloc[idx, 0]).strip()
        texte_complet = f"{df.iloc[prev, last_col]} {morceau}".strip()
        if texte_complet.count('"') == 1 and texte_complet.endswith('"'):
            texte_complet = texte_complet[:-1].strip()
        df.iloc[prev, last_col] = texte_complet

        for offset in range(1, nb_cols - last_col):
            val = df.iloc[idx, offset]
            if pd.notna(val):
                df.iloc[prev, last_col + offset] = val

    df = df.drop(index=lignes_cassees).reset_index(drop=True)

    # Correction du décalage Louis C.K. (durée glissée dans 'rating')
    masque = df["duration"].isna() & df["rating"].str.contains("min", na=False)
    df.loc[masque, "duration"] = df.loc[masque, "rating"]
    df.loc[masque, "rating"] = np.nan

    # Doublons et espaces parasites
    df = df.drop_duplicates(subset="show_id").copy()
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    # Typage des dates et années
    df["release_year"] = pd.to_numeric(df["release_year"], errors="raise").astype("int64")
    df["date_added"] = pd.to_datetime(df["date_added"], format="mixed", errors="coerce")
    df["year_added"] = df["date_added"].dt.year.astype("Int64")
    df["month_added"] = df["date_added"].dt.month.astype("Int64")

    # Valeurs manquantes textuelles
    for col in ["director", "cast", "country", "rating"]:
        df[col] = df[col].fillna("Unknown")

    # Extraction durée (films) et saisons (séries)
    duree_num = pd.to_numeric(
        df["duration"].str.extract(r"(\d+)")[0], errors="coerce"
    ).astype("Int64")
    df["duration_minutes"] = duree_num.where(df["type"] == "Movie")
    df["seasons"] = duree_num.where(df["type"] == "TV Show")

    return df


df = charger_et_nettoyer(RAW_PATH)
df.to_csv(OUTPUT_DIR / "netflix_cleaned.csv", index=False, encoding="utf-8-sig")


# ==========================================
# 2. TABLES ANALYTIQUES (PAYS, GENRES, EVOLUTION)
# ==========================================
# Un titre peut avoir plusieurs pays/genres séparés par des virgules :
# on les éclate (explode) pour compter correctement les titres uniques par dimension.
countries_exploded = (
    df[["show_id", "type", "country"]]
    .assign(country=lambda x: x["country"].str.split(","))
    .explode("country")
)
countries_exploded["country"] = countries_exploded["country"].str.strip()
countries_valid = countries_exploded[
    (countries_exploded["country"] != "") & (countries_exploded["country"] != "Unknown")
]

top_countries = (
    countries_valid.groupby("country")["show_id"]
    .nunique()
    .sort_values(ascending=False)
    .reset_index(name="nb_titres")
)

genres_exploded = (
    df[["show_id", "type", "listed_in"]]
    .assign(genre=lambda x: x["listed_in"].str.split(","))
    .explode("genre")
)
genres_exploded["genre"] = genres_exploded["genre"].str.strip()
genres_valid = genres_exploded[genres_exploded["genre"] != ""]

top_genres = (
    genres_valid.groupby("genre")["show_id"]
    .nunique()
    .sort_values(ascending=False)
    .reset_index(name="nb_titres")
)

yearly_evolution = (
    df.dropna(subset=["year_added"])
    .assign(year_added=lambda x: x["year_added"].astype(int))
    .groupby(["year_added", "type"])["show_id"]
    .nunique()
    .unstack(fill_value=0)
    .sort_index()
)
yearly_evolution["Total"] = yearly_evolution["Movie"] + yearly_evolution["TV Show"]


# ==========================================
# 3. MODELISATION DES KPI METIER
# ==========================================
total_titles = df["show_id"].nunique()
movies = df[df["type"] == "Movie"]
shows = df[df["type"] == "TV Show"]

nb_movies = movies["show_id"].nunique()
nb_shows = shows["show_id"].nunique()
nb_countries = countries_valid["country"].nunique()
nb_genres = genres_valid["genre"].nunique()
peak_year = int(yearly_evolution["Total"].idxmax())
peak_count = int(yearly_evolution["Total"].max())

kpi_data = [
    ("Nombre total de titres", total_titles),
    ("Nombre de films", nb_movies),
    ("Nombre de séries", nb_shows),
    ("Part des films (%)", round(nb_movies / total_titles * 100, 1)),
    ("Part des séries (%)", round(nb_shows / total_titles * 100, 1)),
    ("Pays représentés (hors Unknown)", nb_countries),
    ("Genres distincts", nb_genres),
    ("Durée moyenne des films (min)", round(float(movies["duration_minutes"].mean()), 1)),
    ("Durée médiane des films (min)", round(float(movies["duration_minutes"].median()), 1)),
    ("Nombre moyen de saisons (séries)", round(float(shows["seasons"].mean()), 2)),
    ("Part des séries à 1 seule saison (%)", round(float((shows["seasons"] == 1).mean() * 100), 1)),
    ("Année record d'ajouts", peak_year),
    ("Titres ajoutés lors de l'année record", peak_count),
]

kpi_df = pd.DataFrame(kpi_data, columns=["Indicateur", "Valeur"])

print("=== TABLE DES KPI NETFLIX ===")
print(kpi_df.to_string(index=False))


# ==========================================
# 4. GRAPHIQUES DECISIONNELS (MATPLOTLIB)
# ==========================================

# Graphique 1 : Répartition Films vs Séries (Donut)
fig, ax = plt.subplots(figsize=(7, 5))
type_counts = df["type"].value_counts()
wedges, texts, autotexts = ax.pie(
    type_counts.values,
    labels=[f"{lbl}\n({val:,})".replace(",", " ") for lbl, val in zip(type_counts.index, type_counts.values)],
    autopct="%1.1f%%",
    startangle=90,
    colors=[NETFLIX_RED, NETFLIX_DARK],
    wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 11},
)
for autotext in autotexts:
    autotext.set_color("white")
    autotext.set_fontweight("bold")
ax.set_title("Répartition du catalogue Netflix : Films vs Séries", fontsize=13, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "01_repartition_films_series.png", dpi=150)
plt.close()

# Graphique 2 : Évolution annuelle des ajouts (Films, Séries, Total)
fig, ax = plt.subplots(figsize=(10, 5))
years = yearly_evolution.index
ax.plot(years, yearly_evolution["Total"], marker="o", linewidth=2.5, color=NETFLIX_DARK, label="Total ajouts")
ax.plot(years, yearly_evolution["Movie"], marker="s", linewidth=2, color=NETFLIX_RED, label="Films")
ax.plot(years, yearly_evolution["TV Show"], marker="^", linewidth=2, color=NETFLIX_GRAY, label="Séries")
ax.set_title("Évolution annuelle des ajouts au catalogue Netflix", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Année d'ajout")
ax.set_ylabel("Nombre de titres ajoutés")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.legend()
plt.tight_layout()
plt.savefig(CHARTS_DIR / "02_evolution_annuelle.png", dpi=150)
plt.close()

# Graphique 3 : Top 10 des pays producteurs
top10_c = top_countries.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(top10_c["country"], top10_c["nb_titres"], color=NETFLIX_RED)
ax.set_title("Top 10 des pays producteurs (titres uniques, coproductions incluses)", fontsize=12, fontweight="bold", pad=12)
ax.set_xlabel("Nombre de titres")
for bar in bars:
    val = int(bar.get_width())
    ax.text(val + 35, bar.get_y() + bar.get_height() / 2, f"{val:,}".replace(",", " "), va="center", fontsize=9)
ax.set_xlim(0, top10_c["nb_titres"].max() * 1.12)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "03_top10_pays.png", dpi=150)
plt.close()

# Graphique 4 : Top 10 des genres
top10_g = top_genres.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(top10_g["genre"], top10_g["nb_titres"], color=NETFLIX_DARK)
ax.set_title("Top 10 des genres les plus représentés sur Netflix", fontsize=12, fontweight="bold", pad=12)
ax.set_xlabel("Nombre de titres")
for bar in bars:
    val = int(bar.get_width())
    ax.text(val + 25, bar.get_y() + bar.get_height() / 2, f"{val:,}".replace(",", " "), va="center", fontsize=9)
ax.set_xlim(0, top10_g["nb_titres"].max() * 1.12)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "04_top10_genres.png", dpi=150)
plt.close()

# Graphique 5 : Durée des films & nombre de saisons des séries
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

durees = movies["duration_minutes"].dropna().astype(int)
axes[0].hist(durees, bins=30, color=NETFLIX_RED, edgecolor="white", alpha=0.9)
axes[0].axvline(durees.mean(), color=NETFLIX_DARK, linestyle="--", linewidth=2, label=f"Moyenne : {durees.mean():.1f} min")
axes[0].set_title("Distribution de la durée des films", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Durée (minutes)")
axes[0].set_ylabel("Nombre de films")
axes[0].legend()

saisons = shows["seasons"].dropna().astype(int).value_counts().sort_index()
saisons_top = saisons[saisons.index <= 8]
axes[1].bar(saisons_top.index.astype(str), saisons_top.values, color=NETFLIX_DARK)
axes[1].set_title("Répartition des séries par nombre de saisons (1 à 8)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Nombre de saisons")
axes[1].set_ylabel("Nombre de séries")
for i, v in enumerate(saisons_top.values):
    axes[1].text(i, v + 25, str(v), ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(CHARTS_DIR / "05_duree_et_saisons.png", dpi=150)
plt.close()

print(f"\n5 graphiques enregistrés dans : {CHARTS_DIR}")


# ==========================================
# 5. EXPORT DU CLASSEUR EXCEL POUR LE DASHBOARD
# ==========================================
excel_path = OUTPUT_DIR / "Netflix_Analysis.xlsx"

# Préparation d'une copie avec date formatée proprement pour Excel
df_excel = df.copy()
df_excel["date_added"] = df_excel["date_added"].dt.strftime("%Y-%m-%d")

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    kpi_df.to_excel(writer, sheet_name="KPI_Summary", index=False)
    yearly_evolution.reset_index().to_excel(writer, sheet_name="Yearly_Evolution", index=False)
    top_countries.to_excel(writer, sheet_name="Top_Countries", index=False)
    top_genres.to_excel(writer, sheet_name="Top_Genres", index=False)
    df_excel.to_excel(writer, sheet_name="Cleaned_Data", index=False)

print(f"Classeur Excel généré dans : {excel_path}")