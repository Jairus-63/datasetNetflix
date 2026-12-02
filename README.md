# Analyse de la performance du catalogue Netflix (Python & Excel)

Projet de **Data Analytics (Content Strategy)** visant à analyser la composition, l'évolution et les dynamiques géographiques et éditoriales du catalogue Netflix afin de formuler des recommandations stratégiques.

> **Note méthodologique :** L'étude porte sur les caractéristiques descriptives du catalogue (8 807 titres jusqu'en septembre 2021) et non sur les données internes d'audience ou de rentabilité.

---

##  Problématique & Objectifs métier

**Problématique :** Comment analyser la composition et l'évolution du catalogue Netflix afin d'identifier les tendances de contenu et d'orienter les décisions stratégiques de programmation ?

L'analyse s'articule autour de **4 axes métier** :
1. **Performance & structure du catalogue :** Répartition Films vs Séries et évolution annuelle des ajouts.
2. **Analyse géographique :** Identification des principaux marchés producteurs (coproductions incluses).
3. **Analyse des genres :** Catégories dominantes et diversité de l'offre éditoriale.
4. **Caractéristiques des contenus :** Durée des films, nombre de saisons des séries et classifications d'âge (`rating`).

---

##  Stack technique & Architecture du projet

* **Langage & Bibliothèques :** Python (`Pandas`, `NumPy`, `Matplotlib`, `Openpyxl`)
* **Reporting & BI :** Microsoft Excel (Tableaux Croisés Dynamiques, cartes KPI, segments interactifs)

```text
Netflix/
├── data/
│   └── netflix_titles.csv          # Jeu de données brut (8 807 titres)
├── notebooks/
│   ├── exploration.py              # Diagnostic initial et contrôle qualité
│   ├── cleaning.py                 # Réparation des anomalies et nettoyage
│   └── analysis.py                 # Calcul des KPI, graphiques et export Excel
├── outputs/
│   ├── charts/                     # Graphiques décisionnels générés (.png)
│   ├── netflix_cleaned.csv         # Dataset nettoyé et standardisé
│   └── Netflix_Analysis.xlsx       # Classeur multi-onglets et Dashboard interactif
├── .gitignore
├── requirements.txt
└── README.md