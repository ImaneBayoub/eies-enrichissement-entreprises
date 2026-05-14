import os, pandas as pd

INPUT = "output/entreprises_classees_final_corrige.csv"
OUTDIR = "rendus_final"
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(INPUT, dtype=str).fillna("")

def keep(df, cols):
    for c in cols:
        if c not in df.columns: df[c] = ""
    return df[cols].copy()

# 1. Référentiel principal
cols_ref = ["ID","Entreprise_recherchee","Nom de l'entreprise","Categorie_sectorielle_finale",
    "Categorie_finale","Pays","Résumé de l'activité","Wikidata_QID","SIREN","SIRET_siege",
    "Confiance_categorisation","Source_categorisation_sectorielle","Secteur_valide"]
ref = keep(df, cols_ref).rename(columns={
    "Nom de l'entreprise": "Nom_standardise",
    "Categorie_sectorielle_finale": "Secteur_final",
    "Categorie_finale": "Categorie_juridique_finale",
    "Résumé de l'activité": "Description_finale",
})
ref.to_csv(f"{OUTDIR}/01_referentiel_entreprises_EIES.csv", index=False, encoding="utf-8-sig")

# 2. Données Wikidata
cols_wiki = ["Wikidata_QID","Label_Wikidata","Description_Wikidata","Résumé de l'activité",
    "Industries","Pays","Type_structure","Chiffre_affaires","Chiffre_affaires_devise",
    "Chiffre_affaires_date","Employes","Employes_date","Site_officiel","Wikipedia_FR","Wikipedia_EN"]
wiki = keep(df, cols_wiki)
wiki = wiki[wiki["Wikidata_QID"].str.strip().ne("")].drop_duplicates(subset=["Wikidata_QID"], keep="last")
wiki.to_csv(f"{OUTDIR}/02_donnees_wikidata.csv", index=False, encoding="utf-8-sig")

# 3. Données INSEE
cols_insee = ["SIREN","SIRET_siege","Nom_complet_INSEE","Raison_sociale","Code_juridique",
    "Categorie_INSEE","Code_NAF","Libelle_NAF","Tranche_effectif","Adresse","Code_postal",
    "Commune","Date_creation","Etat_administratif"]
insee = keep(df, cols_insee)
insee = insee[insee["SIREN"].str.strip().ne("")].drop_duplicates(subset=["SIREN"], keep="last")
insee.to_csv(f"{OUTDIR}/03_donnees_insee.csv", index=False, encoding="utf-8-sig")

# 4. Table de pilotage / corrections
cols_pil = ["Entreprise_recherchee","Nom de l'entreprise","Wikidata_QID","SIREN","SIRET_siege",
    "Categorie_sectorielle_finale","Categorie_sectorielle_INSEE","Categorie_sectorielle_Embedding",
    "Accord_INSEE_Embedding","Diagnostic_categorisation","Confiance_categorisation",
    "Source_categorisation_sectorielle"]
pil = keep(df, cols_pil).rename(columns={
    "Nom de l'entreprise": "Nom_standardise",
    "Wikidata_QID": "Wikidata_QID_detecte",
    "SIREN": "SIREN_detecte",
    "SIRET_siege": "SIRET_siege_detecte",
    "Categorie_sectorielle_finale": "Secteur_detecte",
})
for c in ["Wikidata_QID_corrige","SIREN_corrige","SIRET_siege_corrige","Secteur_corrige","Statut_validation","Commentaire_correction"]:
    pil[c] = ""
pil.to_csv(f"{OUTDIR}/04_table_pilotage_corrections.csv", index=False, encoding="utf-8-sig")

# 5. Version courte pour les collègues
cols_court = ["Entreprise_recherchee","Nom_standardise","Secteur_final","Categorie_juridique_finale",
    "Pays","Description_finale","Confiance_categorisation"]
court = keep(ref, cols_court)
court.to_csv(f"{OUTDIR}/05_version_collegues.csv", index=False, encoding="utf-8-sig")

print("Rendus générés dans", OUTDIR)
for f in os.listdir(OUTDIR):
    print(f"  {f}")
