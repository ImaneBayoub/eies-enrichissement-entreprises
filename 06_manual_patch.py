import os, shutil, pandas as pd
from datetime import datetime

SRC = "output/entreprises_classees_final_corrected.csv"
DST = "output/entreprises_classees_final_corrige.csv"

PATCH = [
    {
        "Entreprise_recherchee": "EDF",
        "Nom de l'entreprise": "Électricité de France",
        "Categorie_sectorielle_finale": "Production d'électricité, distribution d'électricité, énergies non fossiles",
        "Categorie_finale": "Entreprise publique",
        "Pays": "France",
        "Résumé de l'activité": "Électricité de France est une entreprise française de production et de fourniture d'électricité.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "SNCF",
        "Nom de l'entreprise": "Société nationale des chemins de fer français",
        "Categorie_sectorielle_finale": "Transport",
        "Categorie_finale": "Entreprise publique",
        "Pays": "France",
        "Résumé de l'activité": "La SNCF est l'entreprise ferroviaire publique française.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "Dassault Aviation",
        "Nom de l'entreprise": "Dassault Aviation",
        "Categorie_sectorielle_finale": "Armement (dont sécurité, surveillance)",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France",
        "Résumé de l'activité": "Dassault Aviation est un constructeur aéronautique français spécialisé dans les avions militaires.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "Véolia",
        "Nom de l'entreprise": "Veolia",
        "Categorie_sectorielle_finale": "Autres",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France",
        "Résumé de l'activité": "Veolia est un groupe français spécialisé dans les services à l'environnement.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "STMicroelectronics",
        "Nom de l'entreprise": "STMicroelectronics",
        "Categorie_sectorielle_finale": "Technologies de l'information et de la communication (dont IA)",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France; Italie; Suisse",
        "Résumé de l'activité": "STMicroelectronics est un groupe franco-italien de semi-conducteurs.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "Setec",
        "Nom de l'entreprise": "Setec",
        "Categorie_sectorielle_finale": "Conseil",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France",
        "Résumé de l'activité": "Setec est un groupe français d'ingénierie et de conseil.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "Saint-Gobain",
        "Nom de l'entreprise": "Saint-Gobain",
        "Categorie_sectorielle_finale": "BTP (dont infrastructures, routes, ports, béton, granulat)",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France",
        "Résumé de l'activité": "Saint-Gobain est un groupe français spécialisé dans la production de matériaux.",
        "Source_categorisation_sectorielle": "Correction_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "McPhy Energy",
        "Nom de l'entreprise": "McPhy Energy",
        "Categorie_sectorielle_finale": "Production d'électricité, distribution d'électricité, énergies non fossiles",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France",
        "Résumé de l'activité": "McPhy Energy est spécialisée dans les équipements de production d'hydrogène bas-carbone.",
        "Source_categorisation_sectorielle": "Ajout_manuelle",
        "Confiance_categorisation": "Haute",
    },
    {
        "Entreprise_recherchee": "Arttic",
        "Nom de l'entreprise": "Arttic",
        "Categorie_sectorielle_finale": "Conseil",
        "Categorie_finale": "Entreprise privée",
        "Pays": "France",
        "Résumé de l'activité": "Arttic est une société de conseil en montage de projets européens.",
        "Source_categorisation_sectorielle": "Ajout_manuelle",
        "Confiance_categorisation": "Haute",
    },
]

def norm(x):
    return str(x or "").strip().lower()

if not os.path.exists(SRC):
    raise FileNotFoundError(f"{SRC} introuvable")

df = pd.read_csv(SRC, dtype=str).fillna("")
backup = f"{SRC}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
shutil.copy2(SRC, backup)
print(f"Backup: {backup}")

for p in PATCH:
    name = p["Entreprise_recherchee"]
    mask = df["Entreprise_recherchee"].map(norm).eq(norm(name))
    if mask.any():
        idx = df.index[mask][0]
        print(f"Correction: {name}")
    else:
        idx = len(df)
        df.loc[idx] = ""
        print(f"Ajout: {name}")
    for col, val in p.items():
        if col not in df.columns:
            df[col] = ""
        df.at[idx, col] = val
    if "Secteur_valide" in df.columns:
        df.at[idx, "Secteur_valide"] = p.get("Categorie_sectorielle_finale", "")

df.to_csv(DST, index=False, encoding="utf-8-sig")
print(f"\nTerminé → {DST}")
