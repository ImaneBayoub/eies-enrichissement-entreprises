import re, time, os, requests, pandas as pd, numpy as np
from urllib.parse import quote

INPUT = "data/entreprises_clean.csv"
OUTPUT = "output/entreprises_clean_wikipedia_enrichi.csv"
WD_API = "https://www.wikidata.org/w/api.php"
HEADERS = {"User-Agent": "EIESPipeline/1.0", "Accept": "application/json"}
session = requests.Session()
session.headers.update(HEADERS)

# Wikidata helpers

def get_with_retry(url, params=None, retries=4, backoff=1.8):
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff ** attempt)
            else:
                r.raise_for_status()
        except requests.exceptions.RequestException:
            if attempt == retries:
                return None
            time.sleep(backoff ** attempt)
    return None

def wd_search(label, lang="fr", limit=8):
    r = get_with_retry(WD_API, {"action": "wbsearchentities", "search": label, "language": lang, "format": "json", "limit": limit})
    return r.json().get("search", []) if r else []

def wd_entity(qid):
    r = get_with_retry(WD_API, {"action": "wbgetentities", "ids": qid, "props": "claims|descriptions|labels|aliases|sitelinks", "languages": "fr|en", "sitefilter": "frwiki|enwiki", "format": "json"})
    return r.json()["entities"].get(qid, {}) if r else {}

def wd_labels(qids, lang="fr"):
    qids = [q for q in qids if q]
    if not qids:
        return {}
    out = {}
    for i in range(0, len(qids), 50):
        chunk = qids[i:i+50]
        r = get_with_retry(WD_API, {"action": "wbgetentities", "ids": "|".join(chunk), "props": "labels", "languages": f"{lang}|en", "format": "json"})
        if r:
            for q in chunk:
                e = r.json()["entities"].get(q, {})
                out[q] = e.get("labels", {}).get(lang, {}).get("value") or e.get("labels", {}).get("en", {}).get("value") or q
    return out

def get_claims(entity, prop):
    return entity.get("claims", {}).get(prop, [])

def item_ids(claims):
    ids = []
    for c in claims:
        v = c.get("mainsnak", {}).get("datavalue", {}).get("value", {})
        if isinstance(v, dict) and v.get("id"):
            ids.append(v["id"])
    return list(dict.fromkeys(ids))

def first_url(claims):
    for c in claims:
        v = c.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""

def best_quantity(claims):
    cand = []
    for c in claims:
        dv = c.get("mainsnak", {}).get("datavalue", {})
        v = dv.get("value", {})
        if not isinstance(v, dict):
            continue
        amt = v.get("amount")
        if amt is None:
            continue
        try:
            amt = float(str(amt).replace("+", ""))
        except Exception:
            continue
        rank = {"preferred": 2, "normal": 1}.get(c.get("rank"), 0)
        p585 = c.get("qualifiers", {}).get("P585", [])
        date = None
        if p585:
            t = p585[0].get("datavalue", {}).get("value", {}).get("time", "")
            date = t.replace("+", "").split("T")[0] if t else None
        cand.append((rank, date or "0000-00-00", amt, v.get("unit", "1")))
    if not cand:
        return None
    cand.sort(reverse=True)
    return {"amount": cand[0][2], "unit": cand[0][3], "date": cand[0][1] if cand[0][1] != "0000-00-00" else None}

def unit_label(uri):
    if not uri or uri == "1":
        return ""
    return wd_labels([uri.rsplit("/", 1)[-1]], "fr").get(uri.rsplit("/", 1)[-1], "")

def wiki_summary(title, lang="fr"):
    if not title:
        return ""
    try:
        r = get_with_retry(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title, safe='')}")
        if r:
            ext = r.json().get("extract", "")
            return ext.strip() if isinstance(ext, str) else ""
    except Exception:
        pass
    return ""

# Name parsing

def name_variants(raw):
    raw = raw.strip()
    aliases = re.findall(r'\(([^)]+)\)', raw)
    base = re.sub(r'\s*\(.*', '', raw).strip()
    seen, out = set(), []
    def add(v):
        v = v.strip()
        if v and v.lower() not in seen:
            seen.add(v.lower()); out.append(v)
    add(base)
    for a in aliases:
        if a.strip().lower() != base.lower():
            add(a)
    if base == base.upper() and len(base) > 3:
        add(base.title())
    add(re.sub(r"\s+", " ", re.sub(r"[&'./,]", " ", base)).strip())
    return out

# Scoring

ORG_QIDS = {"Q783794","Q4830453","Q43229","Q167037","Q891723","Q163740","Q6881511"}
SUB_QIDS = ORG_QIDS | {"Q1137809","Q3918","Q327333","Q45400320","Q2154759","Q1616075"}
BAD_DESC = {"album","film","commune","chanson","roman","personnage","acteur","actrice",
            "footballeur","musicien","homme politique","politicien","écrivain","artiste",
            "village","rivière","montagne","prénom"}

def score_candidate(search_name, candidate, entity):
    target, label, desc = (s.strip().lower() for s in [search_name, candidate.get("label",""), candidate.get("description","")])
    score = 0
    if label == target: score += 12
    elif target in label: score += 5
    elif label in target: score += 4
    elif any(w in label for w in target.split() if len(w) > 4): score += 2
    if any(k in desc for k in BAD_DESC): score -= 10
    p31 = set(item_ids(get_claims(entity, "P31")))
    if p31 & ORG_QIDS: score += 10
    elif p31 & SUB_QIDS: score += 8
    if get_claims(entity, "P452"): score += 3
    if get_claims(entity, "P1454"): score += 3
    ed = (entity.get("descriptions",{}).get("fr",{}).get("value","") or entity.get("descriptions",{}).get("en",{}).get("value","")).lower()
    if ed: score += 1
    if any(w in ed for w in ("entreprise","société","company","corporation","groupe")): score += 4
    return score

# Candidate selection

def best_candidate(raw_name):
    variants = name_variants(raw_name)
    seen, scored = set(), []
    for variant in variants:
        for lang in ("fr", "en"):
            for c in wd_search(variant, lang):
                if c["id"] in seen:
                    continue
                seen.add(c["id"])
                entity = wd_entity(c["id"])
                sc = score_candidate(variant, c, entity)
                scored.append((sc, c["id"], entity))
            if scored and max(s for s,_,_ in scored) >= 15:
                break
        if scored and max(s for s,_,_ in scored) >= 20:
            break
    if not scored:
        return None, None
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored[0][0] < 3:
        return None, None
    return scored[0][1], scored[0][2]

# Enrichment

TYPE_RULES = {
    "association": ({"Q48204","Q163740","Q2061186","Q16970"}, {"association","fondation","association loi de 1901","syndicat professionnel"}),
    "organisme public": ({"Q327333","Q7075","Q7210356","Q3918","Q4287745","Q31855"}, {"établissement public","administration publique","agence gouvernementale"}),
    "entreprise publique": (set(), {"société d'économie mixte","entreprise publique","établissement public industriel et commercial"}),
    "entreprise privée": ({"Q783794","Q4830453","Q6881511","Q891723","Q45400320","Q2154759","Q1616075","Q1137809","Q11032","Q1194970"},
                          {"société anonyme","société par actions simplifiée","sas","sarl","corporation","public limited company",
                           "limited liability company","joint-stock company","holding company","cooperative","private company","gmbh"}),
    "organisme privé": ({"Q43229"}, {"fondation","organisation privée","fonds de dotation"}),
}
PUBLIC_DESC = {"agence nationale","agence de l'état","établissement public","organisme public","service public","administration","ministère","préfecture","collectivité","région"}

def infer_type(p31, legal_labels, description):
    lf = {l.lower() for l in legal_labels if l}
    p31s = set(p31)
    desc = description.lower()
    for cat, (p31_set, lf_set) in TYPE_RULES.items():
        if p31s & p31_set or lf & lf_set:
            return cat
    if any(k in desc for k in PUBLIC_DESC):
        return "organisme public"
    return "autre / à vérifier"

def enrich(name, qid, entity):
    cache = {}
    def labels_for(qids):
        qids = [q for q in qids if q]
        missing = [q for q in qids if q not in cache]
        if missing:
            cache.update(wd_labels(missing))
        return [cache[q] for q in qids if q in cache]

    desc = entity.get("descriptions",{}).get("fr",{}).get("value","") or entity.get("descriptions",{}).get("en",{}).get("value","") or ""
    label = entity.get("labels",{}).get("fr",{}).get("value","") or entity.get("labels",{}).get("en",{}).get("value","") or name
    tf = entity.get("sitelinks",{}).get("frwiki",{}).get("title","")
    te = entity.get("sitelinks",{}).get("enwiki",{}).get("title","")
    ws = wiki_summary(tf) or wiki_summary(te, "en") or desc

    p31_ids = item_ids(get_claims(entity, "P31"))
    ind_ids = item_ids(get_claims(entity, "P452"))
    lf_ids = item_ids(get_claims(entity, "P1454"))
    hq_ids = item_ids(get_claims(entity, "P159"))
    co_ids = item_ids(get_claims(entity, "P17"))
    url = first_url(get_claims(entity, "P856"))
    rev = best_quantity(get_claims(entity, "P2139"))
    emp = best_quantity(get_claims(entity, "P1128"))

    ind_labels = labels_for(ind_ids)
    lf_labels = labels_for(lf_ids)
    hq_labels = labels_for(hq_ids)
    co_labels = labels_for(co_ids)
    p31_labels = labels_for(p31_ids)

    ts = infer_type(p31_ids, lf_labels, desc)
    if ts == "autre / à vérifier" and (rev or emp):
        ts = "entreprise privée"

    return {
        "Entreprise_recherchee": name, "Label_Wikidata": label, "Wikidata_QID": qid,
        "Description_Wikidata": desc, "Resume_activite": ws,
        "Industries": "; ".join(ind_labels), "InstanceOf_QIDs": "; ".join(p31_ids),
        "InstanceOf_Labels": "; ".join(p31_labels), "Forme_juridique": "; ".join(lf_labels),
        "Type_structure": ts, "Pays": "; ".join(co_labels), "Siege": "; ".join(hq_labels),
        "Chiffre_affaires": rev["amount"] if rev else "",
        "Chiffre_affaires_devise": unit_label(rev["unit"]) if rev else "",
        "Chiffre_affaires_date": rev["date"] if rev else "",
        "Employes": emp["amount"] if emp else "", "Employes_date": emp["date"] if emp else "",
        "Site_officiel": url,
        "Wikipedia_FR": f"https://fr.wikipedia.org/wiki/{quote(tf.replace(' ','_'))}" if tf else "",
        "Wikipedia_EN": f"https://en.wikipedia.org/wiki/{quote(te.replace(' ','_'))}" if te else "",
    }

def empty(name):
    cols = ["Entreprise_recherchee","Label_Wikidata","Wikidata_QID","Description_Wikidata","Resume_activite",
            "Industries","InstanceOf_QIDs","InstanceOf_Labels","Forme_juridique","Type_structure",
            "Pays","Siege","Chiffre_affaires","Chiffre_affaires_devise","Chiffre_affaires_date",
            "Employes","Employes_date","Site_officiel","Wikipedia_FR","Wikipedia_EN"]
    return {c: (name if c == "Entreprise_recherchee" else "") for c in cols}

# Main

df = pd.read_csv(INPUT)
col = "Entreprise" if "Entreprise" in df.columns else df.columns[0]
companies = df[col].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique()
print(f"{len(companies)} entreprises uniques")

out_cols = list(empty("").keys())
if os.path.exists(OUTPUT):
    existing = pd.read_csv(OUTPUT, dtype=str).fillna("")
    done = set(existing["Entreprise_recherchee"].dropna().astype(str).str.strip())
    rows = existing.to_dict("records")
    print(f"Reprise : {len(done)} déjà traitées")
else:
    done, rows = set(), []

remaining = [c for c in companies if c not in done]
print(f"Restantes : {len(remaining)}")

for i, name in enumerate(remaining, 1):
    print(f"\n[{i}/{len(remaining)}] {name}")
    try:
        qid, entity = best_candidate(name)
        row = enrich(name, qid, entity) if qid else empty(name)
    except Exception as e:
        print(f"ERREUR: {e}")
        row = empty(name)
    rows.append(row)
    pd.DataFrame(rows, columns=out_cols).to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    time.sleep(0.25)

print(f"\nTerminé → {OUTPUT}")
