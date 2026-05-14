# Pipeline d'enrichissement et classification d'entreprises

## Structure du projet

```
eies/
├── data/                          # Données sources (entrées)
│   └── entreprises_clean.csv      # Fichier source : liste d'entreprises
│
├── output/                        # Sorties générées par la pipeline
│   ├── entreprises_clean_wikipedia_enrichi.csv   # Sortie étapes 1-2
│   ├── entreprises_final.csv                     # Checkpoint étape 3
│   ├── table_insee.csv                           # Données INSEE brutes
│   ├── table_pilotage.csv                        # Table éditable manuellement
│   ├── entreprises_classees_final_corrected.csv  # Sortie étape 5
│   └── entreprises_classees_final_corrige.csv    # Sortie étape 6
│
├── checkpoints_entreprises/       # Checkpoints de reprise (étape 5)
├── eval_pipeline/                 # Diagnostics de classification
├── rendus_final/                  # Fichiers de rendu (étape 7)
├── venv/                          # Environnement virtuel Python
├── 00_extract_data.py             # Extraction depuis BDD Entreprises.xlsx
├── 01_wikidata_enrichment.py      # Wikidata + Wikipedia enrichment
├── 02_siren_addition.py           # SIREN depuis Wikidata
├── 03_insee_enrichment.py         # INSEE data enrichment
├── 04_company_correction.py       # Correction manuelle Wikidata/INSEE
├── 05_sector_classification.py    # Classification sectorielle (embeddings)
├── 06_manual_patch.py             # Patch manuel post-classification
├── 07_final_rendu.py              # Generation des fichiers de rendu
└── README.md
```

## Pipeline détaillée

### Étape 1 — `01_wikidata_enrichment.py`
**Rôle :** Enrichit chaque entreprise avec les données Wikidata et Wikipedia.

- **Entrée :** `data/entreprises_clean.csv`
- **Sortie :** `output/entreprises_clean_wikipedia_enrichi.csv`
- Ce qu'il fait : recherche le meilleur candidat Wikidata (scoring), récupère label, description, industries, forme juridique, type de structure, pays, siège, CA, effectifs, site officiel, résumé Wikipedia.

### Étape 2 — `02_siren_addition.py`
**Rôle :** Ajoute le numéro SIREN depuis Wikidata.

- **Entrée :** `output/entreprises_clean_wikipedia_enrichi.csv`
- **Sortie :** mise à jour **in-place** du même fichier
- Méthode : propriété P1297 (SIREN direct) ou P3608 (TVA intracommunautaire → extraction SIREN France).

### Étape 3 — `03_insee_enrichment.py`
**Rôle :** Enrichit avec l'API Recherche Entreprises (INSEE).

- **Entrée :** `output/entreprises_clean_wikipedia_enrichi.csv`
- **Sorties :**
  - `output/entreprises_final.csv` — checkpoint de reprise
  - `output/table_insee.csv` — données INSEE brutes (1 ligne / SIREN)
  - `output/table_pilotage.csv` — table légère éditable à la main
- Scoring des candidats INSEE (similarité textuelle, domaine web, cohérence géographique, etc.) et catégorisation juridique.

### Étape 4 — `04_company_correction.py`
**Rôle :** Applique des corrections ciblées sur des entreprises spécifiques.

- **Entrée :** `output/entreprises_final.csv`
- **Sortie :** mise à jour du même fichier + `output/table_pilotage.csv`
- Corrige QID Wikidata, SIREN, etc. pour les entreprises mal identifiées.

### Étape 5 — `05_sector_classification.py`
**Rôle :** Classifie chaque entreprise dans une catégorie sectorielle.

- **Entrée :** `output/entreprises_final.csv`
- **Sortie :** `output/entreprises_classees_final_corrected.csv`
- Méthodes : mapping NAF, règles par mots-clés, embedding sémantique (bi-encoder `bge-m3` + cross-encoder `bge-reranker-v2-m3`). Genère heatmaps et diagnostics dans `eval_pipeline/`.

### Étape 6 — `06_manual_patch.py`
**Rôle :** Applique des corrections manuelles directes sur le fichier classifié.

- **Entrée :** `output/entreprises_classees_final_corrected.csv`
- **Sortie :** `output/entreprises_classees_final_corrige.csv`
- Remplace les valeurs (secteur, catégorie juridique, résumé…) pour N entreprises ciblées.

### Étape 7 — `07_final_rendu.py`
**Rôle :** Génère les fichiers de rendu final à partir du fichier corrigé.

- **Entrée :** `output/entreprises_classees_final_corrige.csv`
- **Sortie :** `rendus_final/` avec 5 fichiers :
  1. `01_referentiel_entreprises_EIES.csv` — référentiel principal
  2. `02_donnees_wikidata.csv` — données Wikidata
  3. `03_donnees_insee.csv` — données INSEE
  4. `04_table_pilotage_corrections.csv` — table de pilotage
  5. `05_version_collegues.csv` — version courte

## Utilisation

```bash
# 1. Activer l'environnement virtuel
source venv/bin/activate

# 2. Exécuter les étapes dans l'ordre
python 01_wikidata_enrichment.py
python 02_siren_addition.py
python 03_insee_enrichment.py
python 04_company_correction.py
python 05_sector_classification.py
python 06_manual_patch.py
python 07_final_rendu.py
```

## Notes

- Chaque étape est **reprisable** : en cas d'interruption, relancer le script reprend où il s'est arrêté.
- L'étape 4 nécessite d'éditer le dictionnaire `CORRECTIONS` dans le script avant de l'exécuter.
- L'étape 5 est conçue pour être exécutée sur GPU (PyTorch + SentenceTransformers). Sur CPU, elle reste fonctionnelle mais plus lente.
