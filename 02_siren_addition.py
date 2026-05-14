import re, time, pandas as pd, requests

INPUT = "output/entreprises_clean_wikipedia_enrichi.csv"
WD_API = "https://www.wikidata.org/w/api.php"
session = requests.Session()
session.headers.update({"User-Agent": "EIESPipeline/1.0", "Accept": "application/json"})

def get_with_retry(url, params=None, retries=5):
    for a in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code == 429:
                time.sleep(1.5 * a)
            elif r.status_code in (500, 502, 503, 504):
                time.sleep(3.0 * a)
            else:
                r.raise_for_status()
        except requests.exceptions.RequestException:
            if a == retries:
                return None
            time.sleep(3.0 * a)
    return None

def siren_from_vat(vat):
    if not vat:
        return ""
    m = re.match(r'^FR\d{2}(\d{9})$', vat.strip().upper())
    return m.group(1) if m else (vat if re.match(r'^\d{9}$', vat.strip()) else "")

def get_siren(qid):
    r = get_with_retry(WD_API, {"action": "wbgetentities", "ids": qid, "props": "claims", "format": "json"})
    if not r:
        return ""
    claims = r.json().get("entities", {}).get(qid, {}).get("claims", {})
    for c in claims.get("P1297", []):
        v = c.get("mainsnak", {}).get("datavalue", {}).get("value", "")
        if re.match(r'^\d{9}$', str(v)):
            return str(v)
    for c in claims.get("P3608", []):
        v = c.get("mainsnak", {}).get("datavalue", {}).get("value", "")
        s = siren_from_vat(str(v))
        if s:
            return s
    return ""

df = pd.read_csv(INPUT, dtype=str).fillna("")
if "SIREN_wikidata" not in df.columns:
    df["SIREN_wikidata"] = ""

mask = (df["Wikidata_QID"] != "") & (df["SIREN_wikidata"] == "")
todo = df[mask]
print(f"À traiter : {len(todo)}, déjà OK : {(df['SIREN_wikidata']!='').sum()}")

found, processed = 0, 0
for idx, row in todo.iterrows():
    siren = get_siren(row["Wikidata_QID"])
    df.at[idx, "SIREN_wikidata"] = siren
    if siren:
        found += 1
    processed += 1
    if processed % 50 == 0 or siren:
        print(f"  {row['Entreprise_recherchee'][:40]:40s} → {'SIREN: '+siren if siren else '(pas de SIREN)'}")
    if processed % 100 == 0:
        df.to_csv(INPUT, index=False, encoding="utf-8-sig")
    time.sleep(0.25)

df.to_csv(INPUT, index=False, encoding="utf-8-sig")
print(f"\nTerminé — {found}/{processed} SIREN trouvés")
