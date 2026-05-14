import re, time, uuid, os, requests, urllib3, pandas as pd
from difflib import SequenceMatcher
from urllib.parse import urlparse

urllib3.disable_warnings()

INPUT = "output/entreprises_clean_wikipedia_enrichi.csv"
OUTPUT_CHECKPOINT = "output/entreprises_final.csv"
OUTPUT_INSEE = "output/table_insee.csv"
OUTPUT_PILOTAGE = "output/table_pilotage.csv"
INSEE_API = "https://recherche-entreprises.api.gouv.fr/search"

SAVE_EVERY = 50
SCORE_MIN_INSEE = 0.50
INSEE_RELIABLE_SCORE = 0.72
INSEE_REVIEW_SCORE = 0.55
DEFAULT_QUERY_LIMIT = 8
MAX_QUERIES_PER_ROW = 6

COLS_WIKIPEDIA = ["Entreprise_recherchee", "Label_Wikidata", "Wikidata_QID", "SIREN_wikidata",
    "Description_Wikidata", "Resume_activite", "Industries", "InstanceOf_QIDs", "InstanceOf_Labels",
    "Forme_juridique", "Type_structure", "Pays", "Siege", "Chiffre_affaires",
    "Chiffre_affaires_devise", "Chiffre_affaires_date", "Employes", "Employes_date",
    "Site_officiel", "Wikipedia_FR", "Wikipedia_EN"]

COLS_INSEE = ["Categorie_finale", "Source_categorie", "Match_INSEE_fiabilite", "Score_margin_INSEE",
    "Raisons_match_INSEE", "Match_INSEE_site_exact", "Requetes_INSEE", "Nb_candidats_INSEE",
    "SIREN", "SIRET_siege", "Nom_complet_INSEE", "Raison_sociale", "Code_juridique",
    "Categorie_INSEE", "Score_match_INSEE", "Code_NAF", "Libelle_NAF", "Tranche_effectif",
    "Adresse", "Code_postal", "Commune", "Date_creation", "Etat_administratif"]

OUTPUT_COLS = ["ID"] + COLS_WIKIPEDIA + COLS_INSEE
COLS_TABLE_INSEE = ["SIREN", "SIRET_siege", "Nom_complet_INSEE", "Raison_sociale", "Code_juridique",
    "Categorie_INSEE", "Code_NAF", "Libelle_NAF", "Tranche_effectif", "Adresse", "Code_postal",
    "Commune", "Date_creation", "Etat_administratif"]

COLS_TABLE_PILOTAGE = ["Entreprise_recherchee", "Wikidata_QID", "Match_QID_confiance",
    "Wikidata_QID_valide", "SIREN", "Match_SIREN_confiance", "SIREN_valide",
    "Categorie_juridique_predicted", "Categorie_juridique_valide", "Source_categorie",
    "Secteur_predicted", "Secteur_valide", "Score_match_INSEE", "Score_margin_INSEE",
    "Raisons_match_INSEE", "Requetes_INSEE"]

# Helpers

def safe_str(x):
    return "" if x is None else str(x).strip()

def normalize(s):
    s = re.sub(r"\([^)]*\)", " ", (s or "").strip().lower())
    s = re.sub(r"[^a-z0-9àâäçéèêëîïôöùûüÿñæœ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def seq_ratio(a, b):
    a, b = normalize(a), normalize(b)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0

def jaccard(a, b):
    sa, sb = set(normalize(a).split()), set(normalize(b).split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0

def one_contains(a, b):
    a, b = normalize(a), normalize(b)
    return bool(a and b and (a in b or b in a))

def extract_domain(url):
    try:
        return urlparse((url or "").strip()).netloc.lower().replace("www.", "")
    except Exception:
        return ""

def clean_name(s):
    prev = None
    c = s or ""
    while prev != c:
        prev, c = c, re.sub(r"\([^()]*\)", "", c)
    return c.strip(" -,;()") or s or ""

PUBLIC_HINTS = {"publique","public","ministère","ministere","établissement public","agence",
    "université","universite","école","ecole","centre national","institut national","service public",
    "collectivité","collectivite"}
PRIVATE_HINTS = {"sas","sarl","sa","holding","conseil","immobilier","travaux","bâtiment","batiment","construction"}

def looks_public(t):
    t = normalize(t)
    return any(h in t for h in PUBLIC_HINTS)

def looks_private(t):
    t = normalize(t)
    return any(h in t for h in PRIVATE_HINTS)

# Manual corrections

MANUAL_CORRECTIONS = {
    "RATP":"Entreprise publique","SNCF":"Entreprise publique","EDF":"Entreprise publique",
    "GRDF":"Entreprise publique","ENEDIS":"Entreprise publique","GDF":"Entreprise publique",
    "RTE":"Entreprise publique","AIR FRANCE":"Entreprise publique","SFIL":"Entreprise publique",
    "INRAE":"Organisme public","INRIA":"Organisme public","INSERM":"Organisme public",
    "CNRS":"Organisme public","ONERA":"Organisme public","IFREMER":"Organisme public",
    "CEA":"Organisme public","BRGM":"Organisme public","CNES":"Organisme public","IRD":"Organisme public",
    "OFB":"Organisme public","ANDRA":"Organisme public","ADEME":"Organisme public",
    "ANSES":"Organisme public","ANAH":"Organisme public","ENPC":"Organisme public",
}

ACRO_TO_NAME = {
    "REGIE AUTONOME DES TRANSPORTS PARISIENS":"RATP","SOCIETE NATIONALE DES CHEMINS DE FER":"SNCF",
    "ELECTRICITE DE FRANCE":"EDF","GAZ DE FRANCE":"GDF",
    "CENTRE NATIONAL DE LA RECHERCHE SCIENTIFIQUE":"CNRS","CENTRE NATIONAL ETUDES SPATIALES":"CNES",
    "BUREAU DE RECHERCHES GEOLOGIQUES":"BRGM","AGENCE NAT GESTION DECHETS RADIOACT":"ANDRA",
    "AGENCE NATIONALE GESTION DECHETS":"ANDRA","INSTITUT DE RECHERCHE POUR DEVELOPPEMENT":"IRD",
    "OFFICE FRANCAIS BIODIVERSITE":"OFB",
}

CATEGORIES_VALIDES = {"Entreprise privée","Entreprise publique","Association","Organisme public","Organisme privé"}

def code_to_cat(code):
    try:
        n = int(str(code).strip())
    except ValueError:
        return ""
    if 1000 <= n <= 1999: return "Organisme public"
    if 2000 <= n <= 2999: return "Organisme privé"
    if 3000 <= n <= 6999: return "Entreprise privée"
    if 7000 <= n <= 7499: return "Entreprise publique"
    if 7500 <= n <= 8999: return "Organisme public"
    if 9100 <= n <= 9199: return "Organisme public"
    if 9200 <= n <= 9399: return "Association"
    if 9900 <= n <= 9999: return "Organisme privé"
    return ""

# Queries

def build_queries(name, label="", website="", siege=""):
    cand = [name, label, clean_name(name), clean_name(label)]
    domain = extract_domain(website)
    if domain:
        brand = domain.split(".")[0].replace("-", " ").strip()
        if brand and len(brand) > 2:
            cand.append(brand)
            if siege:
                cand.append(f"{brand} {siege}")
    if siege:
        cand += [f"{clean_name(name)} {siege}"] if name else []
        cand += [f"{clean_name(label)} {siege}"] if label else []
    seen, out = set(), []
    for q in cand:
        qn = normalize(safe_str(q))
        if q and qn and qn not in seen:
            seen.add(qn); out.append(q)
    return out[:MAX_QUERIES_PER_ROW]

# API INSEE

def search_insee(query, limit=DEFAULT_QUERY_LIMIT, retries=6):
    for a in range(1, retries + 1):
        try:
            r = requests.get(INSEE_API, params={"q": query, "page": 1, "per_page": limit}, timeout=20)
            if r.status_code == 429:
                time.sleep(2**a); continue
            r.raise_for_status()
            return r.json().get("results", [])
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(min(60, 5*a))
        except Exception:
            if a == retries:
                return []
            time.sleep(2**a)
    return []

def search_by_siren(siren):
    siren = re.sub(r"\D", "", siren)
    if len(siren) != 9:
        return []
    try:
        r = requests.get(INSEE_API, params={"q": siren, "page": 1, "per_page": 1}, timeout=20)
        r.raise_for_status()
        return r.json().get("results", [])
    except Exception:
        return []

def search_multi(queries, siren_hint=""):
    if siren_hint:
        direct = search_by_siren(siren_hint)
        if direct:
            return direct
    seen, results = set(), []
    for q in queries:
        qn = normalize(safe_str(q))
        if not q or not qn or qn in seen:
            continue
        seen.add(qn)
        results.extend(search_insee(q))
    merged = {}
    for r in results:
        key = safe_str(r.get("siren","")) or f"__{safe_str(r.get('nom_complet',''))}"
        if key not in merged:
            merged[key] = r
    return list(merged.values())

# Scoring

def score_candidate(name, result, label="", desc="", resume="", type_struct="", website="", siege=""):
    nc = safe_str(result.get("nom_complet",""))
    rs = safe_str(result.get("nom_raison_sociale",""))
    siege_data = result.get("siege") or {}
    commune = safe_str(siege_data.get("commune",""))
    candidates = [x for x in [nc, rs] if x]

    score, reasons = 0.0, []
    sr = max([seq_ratio(name, c) for c in candidates] + [0.0])
    tj = max([jaccard(name, c) for c in candidates] + [0.0])
    score += 0.28 * sr + 0.18 * tj
    if any(normalize(name) == normalize(c) for c in candidates):
        score += 0.28; reasons.append("exact_name")
    if any(one_contains(name, c) for c in candidates):
        score += 0.10; reasons.append("contains_name")

    if label:
        sr2 = max([seq_ratio(label, c) for c in candidates] + [0.0])
        tj2 = max([jaccard(label, c) for c in candidates] + [0.0])
        score += 0.18 * sr2 + 0.10 * tj2
        if any(normalize(label) == normalize(c) for c in candidates):
            score += 0.22; reasons.append("wikidata_label_exact")
        elif sr2 >= 0.92:
            score += 0.08; reasons.append("wikidata_label_close")

    domain = extract_domain(website)
    if domain:
        brand = domain.split(".")[0].replace("-", " ")
        for c in candidates:
            if brand and brand in normalize(c):
                score += 0.25; reasons.append("domain_brand_in_name"); break

    if siege and commune:
        if normalize(siege) == normalize(commune):
            score += 0.08; reasons.append("same_city")
        elif one_contains(siege, commune):
            score += 0.04; reasons.append("same_city_partial")

    wd_text = " ".join([desc, resume, type_struct]).lower()
    insee_text = " ".join([nc, rs, siege_data.get("libelle_activite_principale","")]).lower()
    cat_insee = code_to_cat(str(result.get("nature_juridique") or result.get("categorie_juridique") or
        result.get("forme_juridique") or result.get("code_juridique") or siege_data.get("nature_juridique","")))

    if looks_public(wd_text) and cat_insee in {"Organisme public","Entreprise publique"}:
        score += 0.12; reasons.append("public_consistent")
    if looks_private(wd_text) and cat_insee == "Entreprise privée":
        score += 0.08; reasons.append("private_consistent")
    if looks_public(wd_text) and cat_insee == "Entreprise privée" and looks_private(insee_text):
        score -= 0.22; reasons.append("public_private_conflict")

    nname = normalize(name)
    if len(nname.replace(" ","")) <= 4:
        score -= 0.12; reasons.append("short_name_penalty")
        sigle = nname.replace(" ","").upper()
        if sigle and re.search(rf"\b{re.escape(sigle)}\b", f"{nc} {rs}".upper()):
            score += 0.20; reasons.append("short_name_exact_acronym")

    return max(0.0, min(score, 1.0)), reasons, cat_insee

def is_medium_ok(info):
    reasons = set(safe_str(info.get("match_reasons","")).split(";"))
    margin = float(info.get("score_margin",0) or 0)
    score = float(info.get("score",0) or 0)
    if reasons & {"exact_name","same_domain_exact","wikidata_label_exact"}: return True
    if (reasons & {"contains_name","same_domain_partial","short_name_exact_acronym","domain_brand_in_name","wikidata_label_close"}) and score >= 0.55 and margin >= 0.03: return True
    return score >= 0.75 and margin > 0.0

# Extract INSEE info

def extract_insee(name, label="", desc="", resume="", type_struct="", website="", siege="", siren_hint=""):
    queries = build_queries(name, label, website, siege)
    results = search_multi(queries, siren_hint)
    if not results:
        return {"found": False, "score": 0.0, "match_reliability": "none"}

    anchor = clean_name(label or name)
    scored = []
    for r in results:
        sc, reasons, _ = score_candidate(anchor, r, label, desc, resume, type_struct, website, siege)
        scored.append((sc, reasons, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_reasons, best = scored[0]
    margin = round(best_score - (scored[1][0] if len(scored) > 1 else 0.0), 3)
    if best_score < 0.20:
        return {"found": False, "score": round(best_score, 3), "match_reliability": "none"}

    sd = best.get("siege") or {}
    cj = (best.get("nature_juridique") or best.get("categorie_juridique") or best.get("forme_juridique")
          or best.get("code_juridique") or sd.get("nature_juridique") or sd.get("categorie_juridique") or "")
    cat = code_to_cat(str(cj))
    site_match = "same_domain_exact" in best_reasons
    if site_match and best_score >= 0.60: reliability = "high"
    elif best_score >= INSEE_RELIABLE_SCORE and margin >= 0.08: reliability = "high"
    elif best_score >= INSEE_REVIEW_SCORE and margin >= 0.03: reliability = "medium"
    else: reliability = "low"

    return {
        "found": True, "score": round(best_score,3), "score_margin": margin,
        "match_reliability": reliability, "match_reasons": "; ".join(best_reasons),
        "match_site_exact": "Oui" if site_match else "Non",
        "queries": " | ".join(queries), "nb_candidates": len(results),
        "siren": safe_str(best.get("siren","")), "siret": safe_str(sd.get("siret","")),
        "nom_complet": safe_str(best.get("nom_complet","")),
        "raison_sociale": safe_str(best.get("nom_raison_sociale","")),
        "code_juridique": str(cj), "categorie_insee": cat,
        "tranche_effectif": safe_str(best.get("tranche_effectif_salarie","")),
        "code_naf": safe_str(sd.get("activite_principale","")),
        "libelle_naf": safe_str(sd.get("libelle_activite_principale","")),
        "adresse": safe_str(sd.get("adresse","")), "code_postal": safe_str(sd.get("code_postal","")),
        "commune": safe_str(sd.get("commune","")), "date_creation": safe_str(best.get("date_creation","")),
        "etat_administratif": safe_str(best.get("etat_administratif","")),
    }

def apply_corrections(name, nom_complet, cat, desc="", resume="", label=""):
    nu = (nom_complet or "").upper()
    words = set(re.split(r"[\s\-_/,()]+", nu))
    for full, acro in ACRO_TO_NAME.items():
        if full in nu and acro in MANUAL_CORRECTIONS:
            c = MANUAL_CORRECTIONS[acro]
            if c != cat: return c, f"correction_nom ({acro})"
    for kw, c in MANUAL_CORRECTIONS.items():
        if set(kw.split()) <= words and c != cat:
            return c, f"correction_nom ({kw})"
    combined = (desc + " " + resume).lower()
    patterns = [
        (r"établissement public (de l'[eé]tat|français|chargé)", "Organisme public"),
        (r"agence (gouvernementale|publique) française", "Organisme public"),
        (r"entreprise (publique|nationale) française", "Entreprise publique"),
        (r"société (nationale|à capitaux d'[eé]tat|majoritairement détenue par l'[eé]tat)", "Entreprise publique"),
    ]
    for pat, c in patterns:
        if re.search(pat, combined) and c != cat:
            return c, "correction_description"
    return cat, "INSEE"

# Enrich row

def enrich_row(name, label="", desc="", resume="", type_struct="", website="", siege="", siren_hint=""):
    info = extract_insee(name, label, desc, resume, type_struct, website, siege, siren_hint)
    if info.get("match_reliability") == "low":
        info = {k: ("" if k in ("siren","siret","nom_complet","raison_sociale","code_juridique",
                "categorie_insee","tranche_effectif","code_naf","libelle_naf","adresse",
                "code_postal","commune","date_creation","etat_administratif") else info.get(k,"")) for k in info}

    cat = info.get("categorie_insee","")
    score = float(info.get("score",0))
    reliability = info.get("match_reliability","none")
    is_ok = True
    if reliability == "low":
        cat_final, source = "Non déterminé", "match_insee_peu_fiable"
        is_ok = False
    elif score < SCORE_MIN_INSEE:
        cat_final, source = "Non déterminé", "score_trop_faible"
        is_ok = False
    elif reliability == "medium" and not is_medium_ok(info):
        cat_final, source = "Non déterminé", "match_insee_ambigu"
        is_ok = False
    else:
        if cat in CATEGORIES_VALIDES:
            cat_final, source = apply_corrections(name, info.get("nom_complet",""), cat, desc, resume, label)
            if reliability == "medium":
                source += "_match_medium"
        else:
            cat_final, source = "Non déterminé", "aucune_source"

    flag = "✓" if is_ok else "~"
    print(f"  {flag} INSEE [{cat or 'N/A'}] score={score:.2f} {reliability} → {cat_final} ({source})")
    return {"Categorie_finale": cat_final, "Source_categorie": source,
        "Match_INSEE_fiabilite": reliability, "Score_margin_INSEE": info.get("score_margin",""),
        "Raisons_match_INSEE": info.get("match_reasons",""), "Match_INSEE_site_exact": info.get("match_site_exact",""),
        "Requetes_INSEE": info.get("queries",""), "Nb_candidats_INSEE": info.get("nb_candidates",""),
        "SIREN": info.get("siren",""), "SIRET_siege": info.get("siret",""),
        "Nom_complet_INSEE": info.get("nom_complet",""), "Raison_sociale": info.get("raison_sociale",""),
        "Code_juridique": info.get("code_juridique",""), "Categorie_INSEE": cat,
        "Score_match_INSEE": score, "Code_NAF": info.get("code_naf",""),
        "Libelle_NAF": info.get("libelle_naf",""), "Tranche_effectif": info.get("tranche_effectif",""),
        "Adresse": info.get("adresse",""), "Code_postal": info.get("code_postal",""),
        "Commune": info.get("commune",""), "Date_creation": info.get("date_creation",""),
        "Etat_administratif": info.get("etat_administratif","")}

def empty_row():
    return {k: "" for k in COLS_INSEE} | {"Categorie_finale": "Non déterminé", "Source_categorie": "erreur"}

# Output tables

def save_tables(rows):
    df_all = pd.DataFrame(rows)
    df_all[OUTPUT_COLS].to_csv(OUTPUT_CHECKPOINT, index=False, encoding="utf-8-sig")

    df_insee = df_all[df_all["SIREN"].str.strip().ne("")][COLS_TABLE_INSEE].drop_duplicates(subset=["SIREN"], keep="last").reset_index(drop=True)
    df_insee.to_csv(OUTPUT_INSEE, index=False, encoding="utf-8-sig")

    df_pil = pd.DataFrame({
        "Entreprise_recherchee": df_all["Entreprise_recherchee"], "Wikidata_QID": df_all["Wikidata_QID"],
        "Match_QID_confiance": "", "Wikidata_QID_valide": "",
        "SIREN": df_all["SIREN"], "Match_SIREN_confiance": df_all["Match_INSEE_fiabilite"], "SIREN_valide": "",
        "Categorie_juridique_predicted": df_all["Categorie_finale"], "Categorie_juridique_valide": "",
        "Source_categorie": df_all["Source_categorie"], "Secteur_predicted": "", "Secteur_valide": "",
        "Score_match_INSEE": df_all["Score_match_INSEE"], "Score_margin_INSEE": df_all["Score_margin_INSEE"],
        "Raisons_match_INSEE": df_all["Raisons_match_INSEE"], "Requetes_INSEE": df_all["Requetes_INSEE"],
    })
    MANUAL_COLS = ["Wikidata_QID_valide","SIREN_valide","Categorie_juridique_valide","Secteur_predicted","Secteur_valide"]
    if os.path.exists(OUTPUT_PILOTAGE):
        existing = pd.read_csv(OUTPUT_PILOTAGE, dtype=str).fillna("")
        existing = existing[["Entreprise_recherchee"] + [c for c in MANUAL_COLS if c in existing.columns]]
        df_pil = df_pil.merge(existing, on="Entreprise_recherchee", how="left", suffixes=("","_ex"))
        for col in MANUAL_COLS:
            ex = f"{col}_ex"
            if ex in df_pil.columns:
                mask = df_pil[ex].str.strip().ne("")
                df_pil.loc[mask, col] = df_pil.loc[mask, ex]
                df_pil.drop(columns=[ex], inplace=True)
    df_pil[COLS_TABLE_PILOTAGE].to_csv(OUTPUT_PILOTAGE, index=False, encoding="utf-8-sig")

# Main

df = pd.read_csv(INPUT, dtype=str).fillna("")
for c in COLS_WIKIPEDIA:
    if c not in df.columns:
        df[c] = ""

os.makedirs("output", exist_ok=True)

done_names, rows_done = set(), []
if os.path.exists(OUTPUT_CHECKPOINT):
    existing = pd.read_csv(OUTPUT_CHECKPOINT, dtype=str).fillna("").drop_duplicates(subset=["Entreprise_recherchee"], keep="last")
    done_names = set(existing["Entreprise_recherchee"].str.strip().tolist())
    rows_done = existing.to_dict("records")
    print(f"Reprise : {len(done_names)} déjà traitées")

new_rows = 0
for i, row in enumerate(df.itertuples(index=False), 1):
    name = safe_str(getattr(row, "Entreprise_recherchee", ""))
    if name in done_names:
        continue
    print(f"[{i:4d}/{len(df)}] {name}")
    try:
        insee = enrich_row(name, safe_str(getattr(row,"Label_Wikidata","")), safe_str(getattr(row,"Description_Wikidata","")),
            safe_str(getattr(row,"Resume_activite","")), safe_str(getattr(row,"Type_structure","")),
            safe_str(getattr(row,"Site_officiel","")), safe_str(getattr(row,"Siege","")),
            safe_str(getattr(row,"SIREN_wikidata","")))
    except Exception as e:
        print(f"  ERREUR: {e}")
        insee = empty_row()
    wiki = {c: safe_str(getattr(row,c,"")) for c in COLS_WIKIPEDIA}
    rows_done.append({"ID": str(uuid.uuid4()), **wiki, **insee})
    done_names.add(name)
    new_rows += 1
    if new_rows % SAVE_EVERY == 0:
        save_tables(rows_done)
    time.sleep(1.0)

save_tables(rows_done)
df_final = pd.read_csv(OUTPUT_CHECKPOINT, dtype=str).fillna("")
print(f"\nTerminé — {len(df_final)} entreprises")
print(f"INSEE: {(df_final['SIREN']!='').sum()}/{len(df_final)} ({((df_final['SIREN']!='').mean()*100):.1f}%)")
print(f"Wikidata: {(df_final['Wikidata_QID']!='').sum()}/{len(df_final)} ({((df_final['Wikidata_QID']!='').mean()*100):.1f}%)")
