import os, re, warnings, pandas as pd, numpy as np, torch, matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

INPUT = "output/entreprises_final.csv"
OUTPUT = "output/entreprises_classees_final_corrected.csv"
CKPT = "checkpoints_entreprises"
os.makedirs(CKPT, exist_ok=True)
SAVE_EVERY = 100

AUTRE = "Autres"
REJECTED = "Non classé (filtré avant classification)"

# Category prototypes

CATEGORY_PROTOTYPES = {
    "Armement (dont sécurité, surveillance)": [
        "entreprise de défense", "groupe de défense", "industrie de défense",
        "fabricant de missiles", "entreprise de sécurité privée", "entreprise de cybersécurité",
        "defense company", "aerospace and defense company", "security company",
        "entreprise de surveillance", "entreprise de sûreté", "private security company",
    ],
    "Industrie fossile (incluant extraction, transport et produits dérivés du fossile)": [
        "entreprise pétrolière et gazière", "oil and gas company", "entreprise de raffinage",
        "entreprise de transport de gaz", "entreprise de pétrochimie", "fabricant de plastiques",
        "entreprise de biocarburants", "petrochemical company", "biofuel company",
    ],
    "Extraction minière, métallurgie, sidérurgie, nucléaire": [
        "entreprise minière", "mining company", "entreprise sidérurgique", "steel company",
        "entreprise du nucléaire", "nuclear company", "entreprise de métallurgie",
    ],
    "Luxe, mode, cosmétiques": [
        "multinationale de la cosmétique", "groupe de luxe", "maison de mode française",
        "marque de luxe", "luxury group", "fashion house", "beauty company",
    ],
    "Banques, finance, assurances": [
        "banque française", "banque", "institution financière", "entreprise d'assurance",
        "groupe financier", "financial institution", "insurance company", "fintech",
    ],
    "Conseil": [
        "cabinet de conseil", "cabinet de conseil en stratégie", "société de conseil",
        "strategy consulting firm", "management consulting firm", "professional services firm",
    ],
    "Technologies de l'information et de la communication (dont IA)": [
        "entreprise de télécommunication", "éditeur de logiciels", "software company",
        "IT services company", "semiconductor company", "entreprise d'intelligence artificielle",
        "artificial intelligence company", "AI company",
    ],
    "Agro-industrie, grande distribution": [
        "entreprise agroalimentaire", "food company", "entreprise de grande distribution",
        "retail company", "food retail company", "entreprise d'agrochimie", "paper company",
    ],
    "BTP (dont infrastructures, routes, ports, béton, granulat)": [
        "entreprise de construction", "construction company", "civil engineering company",
        "fabricant de matériaux de construction", "groupe de construction et de concessions",
    ],
    "Transport": [
        "compagnie aérienne", "airline", "compagnie maritime", "shipping company",
        "entreprise de transport ferroviaire", "logistics company",
    ],
    "Production d'électricité, distribution d'électricité, énergies non fossiles": [
        "entreprise de production d'électricité", "electric utility company",
        "renewable energy company", "énergie renouvelable", "solar energy company",
    ],
    "Autres": ["conglomérat diversifié", "holding industrielle diversifiée", "diversified industrial group"],
}

# NAF mapping

NAF_MAP = {
    "05.10Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","05.20Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "07.10Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","07.21Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "07.29Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","08.11Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "08.12Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","08.91Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "08.92Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","08.93Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "08.99Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.10Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.20Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.31Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.32Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.33Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.34Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.41Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.42Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.43Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.44Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.45Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.46Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.51Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.52Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "24.53Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","24.54Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "25.50A":"Extraction minière, métallurgie, sidérurgie, nucléaire","25.50B":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "25.61Z":"Extraction minière, métallurgie, sidérurgie, nucléaire","25.62A":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "25.62B":"Extraction minière, métallurgie, sidérurgie, nucléaire","38.22Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "46.72Z":"Extraction minière, métallurgie, sidérurgie, nucléaire",
    "06.10Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "06.20Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "09.10Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "19.10Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "19.20Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "46.71Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "20.14Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "20.59Z":"Industrie fossile (incluant extraction, transport et produits dérivés du fossile)",
    "25.40Z":"Armement (dont sécurité, surveillance)","30.40Z":"Armement (dont sécurité, surveillance)",
    "80.10Z":"Armement (dont sécurité, surveillance)","80.20Z":"Armement (dont sécurité, surveillance)",
    "80.30Z":"Armement (dont sécurité, surveillance)",
    "35.11Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.12Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.13Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.14Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.21Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.22Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.23Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.30Z":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "03.11Z":"Agro-industrie, grande distribution","03.12Z":"Agro-industrie, grande distribution",
    "03.21Z":"Agro-industrie, grande distribution",
    "10.11Z":"Agro-industrie, grande distribution","10.12Z":"Agro-industrie, grande distribution",
    "10.13A":"Agro-industrie, grande distribution","10.13B":"Agro-industrie, grande distribution",
    "10.20Z":"Agro-industrie, grande distribution","10.31Z":"Agro-industrie, grande distribution",
    "10.32Z":"Agro-industrie, grande distribution","10.39A":"Agro-industrie, grande distribution",
    "10.39B":"Agro-industrie, grande distribution","10.41A":"Agro-industrie, grande distribution",
    "10.41B":"Agro-industrie, grande distribution","10.42Z":"Agro-industrie, grande distribution",
    "10.51A":"Agro-industrie, grande distribution","10.51B":"Agro-industrie, grande distribution",
    "10.51C":"Agro-industrie, grande distribution","10.51D":"Agro-industrie, grande distribution",
    "10.52Z":"Agro-industrie, grande distribution","10.61A":"Agro-industrie, grande distribution",
    "10.61B":"Agro-industrie, grande distribution","10.62Z":"Agro-industrie, grande distribution",
    "10.71A":"Agro-industrie, grande distribution","10.71B":"Agro-industrie, grande distribution",
    "10.71C":"Agro-industrie, grande distribution","10.71D":"Agro-industrie, grande distribution",
    "10.72Z":"Agro-industrie, grande distribution","10.73Z":"Agro-industrie, grande distribution",
    "10.81Z":"Agro-industrie, grande distribution","10.82Z":"Agro-industrie, grande distribution",
    "10.83Z":"Agro-industrie, grande distribution","10.84Z":"Agro-industrie, grande distribution",
    "10.85Z":"Agro-industrie, grande distribution","10.86Z":"Agro-industrie, grande distribution",
    "10.89Z":"Agro-industrie, grande distribution","10.91Z":"Agro-industrie, grande distribution",
    "10.92Z":"Agro-industrie, grande distribution","11.01Z":"Agro-industrie, grande distribution",
    "11.02A":"Agro-industrie, grande distribution","11.02B":"Agro-industrie, grande distribution",
    "11.03Z":"Agro-industrie, grande distribution","11.04Z":"Agro-industrie, grande distribution",
    "11.05Z":"Agro-industrie, grande distribution","11.06Z":"Agro-industrie, grande distribution",
    "11.07A":"Agro-industrie, grande distribution","11.07B":"Agro-industrie, grande distribution",
    "20.15Z":"Agro-industrie, grande distribution","20.20Z":"Agro-industrie, grande distribution",
    "46.75Z":"Agro-industrie, grande distribution",
    "02.10Z":"Agro-industrie, grande distribution","02.20Z":"Agro-industrie, grande distribution",
    "02.30Z":"Agro-industrie, grande distribution",
    "16.10A":"Agro-industrie, grande distribution","16.10B":"Agro-industrie, grande distribution",
    "16.21Z":"Agro-industrie, grande distribution","16.22Z":"Agro-industrie, grande distribution",
    "16.23Z":"Agro-industrie, grande distribution","16.24Z":"Agro-industrie, grande distribution",
    "16.29Z":"Agro-industrie, grande distribution",
    "17.11Z":"Agro-industrie, grande distribution","17.12Z":"Agro-industrie, grande distribution",
    "17.21A":"Agro-industrie, grande distribution","17.21B":"Agro-industrie, grande distribution",
    "17.21C":"Agro-industrie, grande distribution","17.22Z":"Agro-industrie, grande distribution",
    "17.23Z":"Agro-industrie, grande distribution","17.24Z":"Agro-industrie, grande distribution",
    "17.29Z":"Agro-industrie, grande distribution","46.73A":"Agro-industrie, grande distribution",
    "47.11A":"Agro-industrie, grande distribution","47.11B":"Agro-industrie, grande distribution",
    "47.11C":"Agro-industrie, grande distribution","47.11D":"Agro-industrie, grande distribution",
    "47.11E":"Agro-industrie, grande distribution","47.11F":"Agro-industrie, grande distribution",
    "14.11Z":"Luxe, mode, cosmétiques","14.13Z":"Luxe, mode, cosmétiques","14.14Z":"Luxe, mode, cosmétiques",
    "14.19Z":"Luxe, mode, cosmétiques","14.20Z":"Luxe, mode, cosmétiques","14.31Z":"Luxe, mode, cosmétiques",
    "14.39Z":"Luxe, mode, cosmétiques","15.11Z":"Luxe, mode, cosmétiques","15.12Z":"Luxe, mode, cosmétiques",
    "15.20Z":"Luxe, mode, cosmétiques","20.42Z":"Luxe, mode, cosmétiques","32.11Z":"Luxe, mode, cosmétiques",
    "32.12Z":"Luxe, mode, cosmétiques","32.13Z":"Luxe, mode, cosmétiques","46.41Z":"Luxe, mode, cosmétiques",
    "46.42Z":"Luxe, mode, cosmétiques","46.45Z":"Luxe, mode, cosmétiques","47.72A":"Luxe, mode, cosmétiques",
    "47.72B":"Luxe, mode, cosmétiques","47.75Z":"Luxe, mode, cosmétiques","47.77Z":"Luxe, mode, cosmétiques",
    "26.11Z":"Technologies de l'information et de la communication (dont IA)","26.12Z":"Technologies de l'information et de la communication (dont IA)",
    "26.20Z":"Technologies de l'information et de la communication (dont IA)","26.30Z":"Technologies de l'information et de la communication (dont IA)",
    "26.40Z":"Technologies de l'information et de la communication (dont IA)","26.51A":"Technologies de l'information et de la communication (dont IA)",
    "26.51B":"Technologies de l'information et de la communication (dont IA)","26.52Z":"Technologies de l'information et de la communication (dont IA)",
    "26.80Z":"Technologies de l'information et de la communication (dont IA)","27.31Z":"Technologies de l'information et de la communication (dont IA)",
    "27.32Z":"Technologies de l'information et de la communication (dont IA)","46.51Z":"Technologies de l'information et de la communication (dont IA)",
    "46.52Z":"Technologies de l'information et de la communication (dont IA)","47.41Z":"Technologies de l'information et de la communication (dont IA)",
    "47.42Z":"Technologies de l'information et de la communication (dont IA)","47.43Z":"Technologies de l'information et de la communication (dont IA)",
    "47.91A":"Technologies de l'information et de la communication (dont IA)","47.91B":"Technologies de l'information et de la communication (dont IA)",
    "58.21Z":"Technologies de l'information et de la communication (dont IA)","58.29A":"Technologies de l'information et de la communication (dont IA)",
    "58.29B":"Technologies de l'information et de la communication (dont IA)","58.29C":"Technologies de l'information et de la communication (dont IA)",
    "61.10Z":"Technologies de l'information et de la communication (dont IA)","61.20Z":"Technologies de l'information et de la communication (dont IA)",
    "61.30Z":"Technologies de l'information et de la communication (dont IA)","61.90Z":"Technologies de l'information et de la communication (dont IA)",
    "62.01Z":"Technologies de l'information et de la communication (dont IA)","62.02A":"Technologies de l'information et de la communication (dont IA)",
    "62.02B":"Technologies de l'information et de la communication (dont IA)","62.03Z":"Technologies de l'information et de la communication (dont IA)",
    "62.09Z":"Technologies de l'information et de la communication (dont IA)","63.11Z":"Technologies de l'information et de la communication (dont IA)",
    "63.12Z":"Technologies de l'information et de la communication (dont IA)","77.33Z":"Technologies de l'information et de la communication (dont IA)",
    "64.11Z":"Banques, finance, assurances","64.19Z":"Banques, finance, assurances","64.20Z":"Banques, finance, assurances",
    "64.30Z":"Banques, finance, assurances","64.91Z":"Banques, finance, assurances","64.92Z":"Banques, finance, assurances",
    "64.99Z":"Banques, finance, assurances","65.11Z":"Banques, finance, assurances","65.12Z":"Banques, finance, assurances",
    "65.20Z":"Banques, finance, assurances","65.30Z":"Banques, finance, assurances","66.11Z":"Banques, finance, assurances",
    "66.12Z":"Banques, finance, assurances","66.19A":"Banques, finance, assurances","66.19B":"Banques, finance, assurances",
    "66.21Z":"Banques, finance, assurances","66.22Z":"Banques, finance, assurances","66.29Z":"Banques, finance, assurances",
    "66.30Z":"Banques, finance, assurances",
    "23.32Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","23.51Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "23.52Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","23.61Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "23.62Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","23.63Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "23.64Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","23.65Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "23.69Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","41.10A":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "41.10B":"BTP (dont infrastructures, routes, ports, béton, granulat)","41.10C":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "41.10D":"BTP (dont infrastructures, routes, ports, béton, granulat)","41.20A":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "41.20B":"BTP (dont infrastructures, routes, ports, béton, granulat)","42.11Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "42.12Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","42.13A":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "42.13B":"BTP (dont infrastructures, routes, ports, béton, granulat)","42.21Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "42.22Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","42.91Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "42.99Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.11Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.12A":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.12B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.13Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.21A":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.21B":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.22A":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.22B":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.29A":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.29B":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.31Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.32A":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.32B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.32C":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.33Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.34Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.39Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.41Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.42Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.43Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.44Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.45Z":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.49Z":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.91A":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.91B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.99A":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.99B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.99C":"BTP (dont infrastructures, routes, ports, béton, granulat)","43.99D":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "43.99E":"BTP (dont infrastructures, routes, ports, béton, granulat)","46.73B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "46.74A":"BTP (dont infrastructures, routes, ports, béton, granulat)","46.74B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "47.52A":"BTP (dont infrastructures, routes, ports, béton, granulat)","47.52B":"BTP (dont infrastructures, routes, ports, béton, granulat)",
    "30.11Z":"Transport","30.12Z":"Transport","30.20Z":"Transport","33.15Z":"Transport","33.16Z":"Transport",
    "49.10Z":"Transport","49.20Z":"Transport","49.31Z":"Transport","49.32Z":"Transport","49.39A":"Transport",
    "49.39B":"Transport","49.39C":"Transport","49.41A":"Transport","49.41B":"Transport","49.41C":"Transport",
    "49.42Z":"Transport","50.10Z":"Transport","50.20Z":"Transport","50.30Z":"Transport","50.40Z":"Transport",
    "51.10Z":"Transport","51.21Z":"Transport","51.22Z":"Transport","52.21Z":"Transport","52.22Z":"Transport",
    "52.23Z":"Transport","77.34Z":"Transport","77.35Z":"Transport",
    "70.10Z":"Conseil","70.22Z":"Conseil","71.12A":"Conseil","71.12B":"Conseil","73.20Z":"Conseil",
    "74.90A":"Conseil","74.90B":"Conseil",
}
NAF_PREFIX4 = {"64.1":"Banques, finance, assurances","64.2":"Banques, finance, assurances",
    "65.1":"Banques, finance, assurances","65.2":"Banques, finance, assurances",
    "65.3":"Banques, finance, assurances","66.1":"Banques, finance, assurances",
    "66.2":"Banques, finance, assurances","66.3":"Banques, finance, assurances",
    "61.1":"Technologies de l'information et de la communication (dont IA)","61.2":"TIC",
    "61.3":"TIC","61.9":"TIC","62.0":"TIC",
    "49.1":"Transport","49.2":"Transport","50.1":"Transport","50.2":"Transport",
    "51.1":"Transport","51.2":"Transport",
    "80.1":"Armement (dont sécurité, surveillance)","80.2":"Armement","80.3":"Armement",
    "35.1":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.2":"Production d'électricité, distribution d'électricité, énergies non fossiles",
    "35.3":"Production d'électricité, distribution d'électricité, énergies non fossiles",
}
NAF_PREFIX2 = {"05":"Extraction minière","06":"Industrie fossile","07":"Extraction minière","08":"Extraction minière",
    "10":"Agro-industrie, grande distribution","11":"Agro-industrie, grande distribution",
    "16":"Agro-industrie, grande distribution","17":"Agro-industrie, grande distribution",
    "24":"Extraction minière","35":"Production d'électricité",
    "41":"BTP","42":"BTP","43":"BTP","49":"Transport","50":"Transport","51":"Transport",
    "64":"Banques, finance, assurances","65":"Banques, finance, assurances","66":"Banques, finance, assurances",
    "80":"Armement (dont sécurité, surveillance)"}

def naf_to_cat(code):
    code = re.sub(r"\s+"," ",str(code or "")).strip().upper().replace(" ","")
    if code in NAF_MAP: return NAF_MAP[code]
    if code[:4] in NAF_PREFIX4:
        c = NAF_PREFIX4[code[:4]]
        return c if c != "TIC" else "Technologies de l'information et de la communication (dont IA)"
    if code[:2] in NAF_PREFIX2:
        c = NAF_PREFIX2[code[:2]]
        if c in ("Extraction minière","Production d'électricité","BTP"):
            long = {"Extraction minière":"Extraction minière, métallurgie, sidérurgie, nucléaire",
                    "Production d'électricité":"Production d'électricité, distribution d'électricité, énergies non fossiles",
                    "BTP":"BTP (dont infrastructures, routes, ports, béton, granulat)"}
            return long[c]
        return c
    return ""

def naf_level(code):
    code = re.sub(r"\s+"," ",str(code or "")).strip().upper().replace(" ","")
    if code in NAF_MAP: return "exact"
    if code[:4] in NAF_PREFIX4: return "prefix4"
    if code[:2] in NAF_PREFIX2: return "prefix2"
    return ""

# Keyword rules

RULES = [
    ("Armement (dont sécurité, surveillance)", ["défense","armement","militaire","missile","munition","radar",
        "cybersécurité","sécurité privée","surveillance","sûreté","gardiennage","optronique","avionique militaire"]),
    ("Industrie fossile (incluant extraction, transport et produits dérivés du fossile)", ["pétrole","gaz naturel",
        "hydrocarbure","raffinage","forage","charbon","pétrochimie","plastique","polymère","biocarburant","biodiesel"]),
    ("Extraction minière, métallurgie, sidérurgie, nucléaire", ["minier","mine","minerai","acier","sidérurgie",
        "métallurgie","aluminium","nucléaire","réacteur","uranium","lithium"]),
    ("Luxe, mode, cosmétiques", ["luxe","mode","fashion","cosmétique","parfum","joaillerie","horlogerie",
        "maroquinerie","beauté","beauty"]),
    ("Banques, finance, assurances", ["banque","bancaire","assurance","assureur","réassurance","financier",
        "fintech","paiement","crédit","asset management","private equity"]),
    ("Agro-industrie, grande distribution", ["agroalimentaire","grande distribution","supermarché","alimentaire",
        "engrais","pesticide","phytosanitaire","papier","bois","sylviculture","seafood"]),
    ("BTP (dont infrastructures, routes, ports, béton, granulat)", ["btp","bâtiment","travaux publics",
        "construction","génie civil","infrastructure","béton","ciment","granulat"]),
    ("Transport", ["transport aérien","compagnie aérienne","airline","transport maritime","shipping",
        "transport ferroviaire","ferroviaire","rail","transport routier","logistique"]),
    ("Technologies de l'information et de la communication (dont IA)", ["logiciel","software","informatique",
        "télécommunications","cloud","data","semi-conducteurs","intelligence artificielle","machine learning",
        "ia générative","ai company"]),
    ("Production d'électricité, distribution d'électricité, énergies non fossiles", ["production d'électricité",
        "énergie renouvelable","solaire","éolienne","hydroélectricité","photovoltaïque","transition énergétique"]),
    ("Conseil", ["cabinet de conseil","consulting","management consulting","audit","professional services","advisory"]),
]

def rule_based(txt):
    txt = txt.lower(); scores = []
    for cat, kws in RULES:
        s = sum(max(1, min(4, len(k.split()))) for k in kws if k in txt)
        if s > 0: scores.append((cat, s))
    if not scores: return None
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[0][0] if scores[0][1] >= 2 else None

# Helpers

BAD_DESC = [r"\bnom de famille\b",r"\bprénom\b",r"\bhomonymie\b",r"\bcommune\b",r"\bville\b",
    r"\bvillage\b",r"\bchanson\b",r"\balbum\b",r"\bacteur\b",r"\bactrice\b",r"\bfootballeur\b",
    r"\bhomme politique\b",r"\bécrivain\b",r"\bassociation\b",r"\bfondation\b",r"\bnon-profit\b",
    r"\binstitut\b",r"\bcentre de recherche\b",r"\bécole\b",r"\buniversité\b",
    r"\bétablissement public\b",r"\bagence gouvernementale\b"]
GOOD_HINTS = ["entreprise","société","groupe","banque","assurance","compagnie","fabricant",
    "industrie","holding","cabinet de conseil","éditeur de logiciel","constructeur","transport"]
MIN_TEXT_LEN = 20

def norm(s): return "" if pd.isna(s) or s is None else str(s).strip()
def lower(s): return norm(s).lower()
def clean(s): return re.sub(r"\s+"," ",norm(s)).strip()

def has_bad(text):
    return any(re.search(p, lower(text)) for p in BAD_DESC)

def good_hint(text):
    return any(h in lower(text) for h in GOOD_HINTS)

def build_text(row):
    strong = ["Label_Wikidata","Description_Wikidata","Resume_activite","Industries","InstanceOf_Labels","Libelle_NAF"]
    weak = ["Forme_juridique","Type_structure","Pays","Siege","Nom_complet_INSEE","Raison_sociale","Categorie_INSEE","Commune"]
    parts = []
    for c in strong:
        v = clean(row.get(c,""))
        if v and v.lower() not in ("nan","non déterminé",""):
            parts.append(v)
            if c in ("Description_Wikidata","Resume_activite","Industries"): parts.append(v)
    for c in weak:
        v = clean(row.get(c,""))
        if v and v.lower() not in ("nan","non déterminé",""): parts.append(v)
    return " | ".join(parts)

def should_keep(row):
    desc=clean(row.get("Description_Wikidata","")); resume=clean(row.get("Resume_activite",""))
    naf=clean(row.get("Libelle_NAF","")); siren=clean(row.get("SIREN","")); label=clean(row.get("Label_Wikidata",""))
    site=clean(row.get("Site_officiel",""))
    if has_bad(desc) or has_bad(resume):
        return (naf or siren), "bad_description_but_keep" if (naf or siren) else "bad_description"
    if len(desc)>=15 or len(resume)>=25: return True, "has_description"
    if naf: return True, "libelle_naf"
    if siren: return True, "siren"
    structured=sum(bool(clean(row.get(c,""))) for c in ["Label_Wikidata","Industries","InstanceOf_Labels",
        "Forme_juridique","Type_structure","Pays","Siege","Site_officiel","Nom_complet_INSEE","Code_NAF"])
    if structured>=3: return True, "structured_fields"
    trust=" ".join([label,desc,resume,clean(row.get("Industries","")),clean(row.get("InstanceOf_Labels","")),
        clean(row.get("Forme_juridique","")),clean(row.get("Pays","")),clean(row.get("Libelle_NAF","")),
        clean(row.get("Nom_complet_INSEE",""))]).lower()
    if good_hint(trust): return True, "good_hint"
    if site and label: return True, "label_and_site"
    if len(build_text(row))>=MIN_TEXT_LEN: return True, "enough_text"
    return False, "too_empty"

# Main

df = pd.read_csv(INPUT, dtype=str).fillna("")
required = ["Entreprise_recherchee","Label_Wikidata","Wikidata_QID","Description_Wikidata","Resume_activite",
    "Industries","InstanceOf_QIDs","InstanceOf_Labels","Forme_juridique","Type_structure","Pays","Siege",
    "Chiffre_affaires","Chiffre_affaires_devise","Chiffre_affaires_date","Employes","Employes_date",
    "Site_officiel","Wikipedia_FR","Wikipedia_EN","ID","Categorie_finale","Source_categorie","SIREN",
    "SIRET_siege","Nom_complet_INSEE","Raison_sociale","Code_juridique","Categorie_INSEE","Score_match_INSEE",
    "Code_NAF","Libelle_NAF","Tranche_effectif","Adresse","Code_postal","Commune","Date_creation","Etat_administratif"]
for c in required:
    if c not in df.columns: df[c] = ""

df["company_text"] = df.apply(build_text, axis=1)
df["naf_category"] = df["Code_NAF"].apply(naf_to_cat)
df["naf_level"] = df["Code_NAF"].apply(naf_level)

keep_flags, reasons = zip(*df.apply(should_keep, axis=1))
df["keep"] = keep_flags; df["filter_reason"] = reasons
df_kept = df[df["keep"]].copy().reset_index(drop=True)
df_rejected = df[~df["keep"]].copy().reset_index(drop=True)

print(f"Total: {len(df)}, gardées: {len(df_kept)}, rejetées: {len(df_rejected)}")

# Embedding models

print("Chargement des modèles...")
bi_enc = SentenceTransformer("BAAI/bge-m3")
cross = CrossEncoder("BAAI/bge-reranker-v2-m3")

# Prototypes
proto_rows = []
for cat, protos in CATEGORY_PROTOTYPES.items():
    for p in protos:
        t = clean(p)
        if t: proto_rows.append({"category": cat, "text": t})
proto_df = pd.DataFrame(proto_rows)

if len(df_kept) > 0:
    print("Encodage...")
    proto_emb = bi_enc.encode(proto_df["text"].tolist(), normalize_embeddings=True, show_progress_bar=True)
    ent_emb = bi_enc.encode(df_kept["company_text"].tolist(), normalize_embeddings=True, show_progress_bar=True)
    S = cosine_similarity(ent_emb, proto_emb)
else:
    S, proto_df = None, pd.DataFrame(columns=["category","text"])

# Classification

TOP_K = 5
BI_HARD = 0.10
BI_MIN = 0.20
CROSS_MIN = 0.20
CROSS_SOFT = 0.15
CROSS_GAP = 0.03

def classify(i, row):
    txt = getattr(row, "company_text")
    desc = clean(getattr(row, "Description_Wikidata",""))
    resume = clean(getattr(row, "Resume_activite",""))
    if (has_bad(desc) or has_bad(resume)) and (clean(getattr(row,"Code_NAF","")) or clean(getattr(row,"Libelle_NAF",""))):
        return {"Categorie_sectorielle_Embedding": AUTRE, "Embedding_Mode": "skipped_bad_desc"}
    rule = rule_based(txt)
    if rule:
        return {"Categorie_sectorielle_Embedding": rule, "Embedding_Mode": "rule"}
    scores = S[i]
    ps = proto_df.copy(); ps["score"] = scores
    best_per_cat = ps.sort_values("score", ascending=False).groupby("category", as_index=False).first().sort_values("score", ascending=False).reset_index(drop=True)
    top = best_per_cat.head(TOP_K).to_dict("records")
    if not top:
        return {"Categorie_sectorielle_Embedding": AUTRE, "Embedding_Mode": "no_candidate"}
    best_bi = float(top[0]["score"])
    if best_bi < BI_HARD:
        return {"Categorie_sectorielle_Embedding": AUTRE, "Embedding_bi_best": best_bi, "Embedding_Mode": "bi_low"}
    pairs = [(txt, c["text"]) for c in top]
    cs = torch.sigmoid(torch.tensor(cross.predict(pairs))).numpy()
    reranked = sorted([{"category":c["category"], "bi":float(c["score"]), "cross":float(cs[i])} for i,c in enumerate(top)], key=lambda x: x["cross"], reverse=True)
    best, second = reranked[0], reranked[1] if len(reranked) > 1 else None
    if best["cross"] >= CROSS_MIN:
        chosen, mode = best["category"], "semantic"
    elif second and best["cross"] >= CROSS_SOFT and (best["cross"] - second["cross"]) >= CROSS_GAP:
        chosen, mode = best["category"], "semantic_soft"
    elif best_bi >= BI_MIN:
        chosen, mode = top[0]["category"], "bi_fallback"
    else:
        chosen, mode = AUTRE, "semantic_reject"
    return {"Categorie_sectorielle_Embedding": chosen, "Embedding_bi_best": best["bi"], "Embedding_cross_best": best["cross"],
        "Embedding_Top_bi": "; ".join(f"{c['category']}:{c['bi']:.3f}" for c in reranked),
        "Embedding_Top_cross": "; ".join(f"{c['category']}:{c['cross']:.3f}" for c in reranked),
        "Embedding_Mode": mode}

# Inject manual sectors from pilotage
manual_sectors = {}
if os.path.exists("output/table_pilotage.csv"):
    pilot = pd.read_csv("output/table_pilotage.csv", dtype=str).fillna("")
    if "Secteur_valide" in pilot.columns:
        manual_sectors = pilot[pilot["Secteur_valide"].str.strip().ne("")][["Entreprise_recherchee","Secteur_valide"]].drop_duplicates(subset="Entreprise_recherchee",keep="last").set_index("Entreprise_recherchee")["Secteur_valide"].to_dict()
        print(f"{len(manual_sectors)} secteurs validés manuellement")
for d in [df, df_kept, df_rejected]:
    d["Secteur_valide"] = d["Entreprise_recherchee"].map(manual_sectors).fillna("")

if len(df_kept) > 0:
    results = []
    for i, row in enumerate(df_kept.itertuples(index=False)):
        if i % 100 == 0: print(f"  {i}/{len(df_kept)}")
        results.append(classify(i, row))
        if len(results) % SAVE_EVERY == 0:
            pd.DataFrame(results).to_csv(os.path.join(CKPT, "partial.csv"), index=False, encoding="utf-8-sig")
    res_df = pd.DataFrame(results)
    df_kept = df_kept.merge(res_df, left_index=True, right_index=True, how="left")
else:
    for c in ["Categorie_sectorielle_Embedding","Embedding_bi_best","Embedding_cross_best","Embedding_Top_bi","Embedding_Top_cross","Embedding_Mode"]:
        df_kept[c] = ""

df_rejected["Categorie_sectorielle_Embedding"] = REJECTED
df_rejected["Embedding_Mode"] = "rejected"

# Final merge

df_final = pd.concat([df_kept, df_rejected], ignore_index=True)

def choose_final(row):
    sv = clean(row.get("Secteur_valide",""))
    if sv: return sv, "Validation_manuelle"
    cn = clean(row.get("naf_category",""))
    ce = clean(row.get("Categorie_sectorielle_Embedding",""))
    desc_ok = not (has_bad(clean(row.get("Description_Wikidata",""))) and has_bad(clean(row.get("Resume_activite",""))))
    has_long = len(clean(row.get("Description_Wikidata",""))) >= 40 or len(clean(row.get("Resume_activite",""))) >= 40
    if ce == REJECTED:
        return (cn, "INSEE_fallback_rejected") if cn else ("", "Aucune")
    if has_long and desc_ok:
        if ce and ce not in (AUTRE, REJECTED): return ce, "Embedding_prioritaire"
        if cn: return cn, "INSEE_fallback"
        return "", "Aucune"
    if cn: return cn, "INSEE_prioritaire"
    if ce and ce not in (AUTRE, REJECTED): return ce, "Embedding_sans_INSEE"
    return "", "Aucune"

final = df_final.apply(choose_final, axis=1)
df_final["Categorie_sectorielle_finale"] = [x[0] for x in final]
df_final["Source_categorisation_sectorielle"] = [x[1] for x in final]
df_final["Accord_INSEE_Embedding"] = df_final.apply(lambda r: "Oui" if clean(r.get("naf_category","")) and clean(r.get("Categorie_sectorielle_Embedding","")) not in ("",REJECTED) and clean(r.get("naf_category","")) == clean(r.get("Categorie_sectorielle_Embedding","")) else "Non" if clean(r.get("naf_category","")) and clean(r.get("Categorie_sectorielle_Embedding","")) not in ("",REJECTED) else "", axis=1)

def confidence(row):
    src = clean(row.get("Source_categorisation_sectorielle",""))
    mode = clean(row.get("Embedding_Mode",""))
    try: cs = float(row.get("Embedding_cross_best","") or 0)
    except: cs = 0
    if src == "Embedding_prioritaire":
        if mode == "rule": return "Haute"
        if mode == "semantic" and cs >= 0.20: return "Moyenne"
        return "Faible"
    if src.startswith("INSEE"): return "Moyenne"
    if src == "Embedding_sans_INSEE": return "Moyenne" if mode == "rule" else "Faible"
    return "Faible"

df_final["Confiance_categorisation"] = df_final.apply(confidence, axis=1)
df_final["Resume_final"] = df_final.apply(lambda r: clean(r.get("Resume_activite","")) or clean(r.get("Description_Wikidata","")) or "", axis=1)
df_final["Nom de l'entreprise"] = df_final.apply(lambda r: clean(r.get("Entreprise_recherchee","")) or clean(r.get("Label_Wikidata","")) or clean(r.get("Nom_complet_INSEE","")), axis=1)

# Export

final_cols = ["ID","Nom de l'entreprise","Entreprise_recherchee","naf_category","Categorie_sectorielle_Embedding",
    "Categorie_sectorielle_finale","Source_categorisation_sectorielle","Accord_INSEE_Embedding","Confiance_categorisation",
    "Categorie_finale","Source_categorie","SIREN","SIRET_siege","Nom_complet_INSEE","Raison_sociale",
    "Code_juridique","Categorie_INSEE","Score_match_INSEE","Code_NAF","Libelle_NAF","naf_level",
    "Tranche_effectif","Adresse","Code_postal","Commune","Date_creation","Etat_administratif",
    "Pays","Type_structure","Chiffre_affaires","Chiffre_affaires_devise","Chiffre_affaires_date",
    "Employes","Employes_date","Resume_final","Description_Wikidata","Industries",
    "Label_Wikidata","Wikidata_QID","Site_officiel","Wikipedia_FR","Wikipedia_EN",
    "keep","filter_reason","Embedding_Mode","Embedding_bi_best","Embedding_cross_best",
    "Embedding_Top_bi","Embedding_Top_cross","Secteur_valide"]
for c in final_cols:
    if c not in df_final.columns: df_final[c] = ""
df_export = df_final[final_cols].copy().rename(columns={"Resume_final":"Résumé de l'activité"})
df_export = df_export.sort_values(["Categorie_sectorielle_finale","Nom de l'entreprise"]).reset_index(drop=True)
df_export.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

# Stats
print(f"\nExporté: {OUTPUT} ({len(df_export)} lignes)")
print("\nCatégories finales:")
print(df_export["Categorie_sectorielle_finale"].value_counts(dropna=False).sort_values(ascending=False).to_string())

# Concordance INSEE vs Embedding
cmp = df_export[df_export["naf_category"].ne("") & df_export["Categorie_sectorielle_Embedding"].ne("") & df_export["Categorie_sectorielle_Embedding"].ne(REJECTED)]
if len(cmp) > 0:
    ok = (cmp["naf_category"] == cmp["Categorie_sectorielle_Embedding"]).sum()
    print(f"\nAccord INSEE vs Embedding: {ok}/{len(cmp)} ({100*ok/len(cmp):.1f}%)")
    confusion = pd.crosstab(cmp["naf_category"], cmp["Categorie_sectorielle_Embedding"], dropna=False)
    confusion.to_csv("eval_pipeline/heatmap_insee_vs_embedding.csv", encoding="utf-8-sig")
    plt.figure(figsize=(16,12))
    plt.imshow(confusion.values, aspect="auto"); plt.colorbar(label="Nombre")
    plt.xticks(range(len(confusion.columns)), confusion.columns, rotation=90)
    plt.yticks(range(len(confusion.index)), confusion.index)
    plt.tight_layout(); plt.savefig("heatmap_insee_vs_embedding.png", dpi=200, bbox_inches="tight"); plt.close()
    print("Heatmap: heatmap_insee_vs_embedding.png")
