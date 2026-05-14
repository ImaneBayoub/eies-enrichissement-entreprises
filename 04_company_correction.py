import re, time, uuid, os, requests, urllib3, pandas as pd
from urllib.parse import quote

urllib3.disable_warnings()

FILE_FINAL = "output/entreprises_final.csv"
FILE_PILOTAGE = "output/table_pilotage.csv"
FILE_INSEE = "output/table_insee.csv"
WD_API = "https://www.wikidata.org/w/api.php"
INSEE_API = "https://recherche-entreprises.api.gouv.fr/search"

session = requests.Session()
session.headers.update({"User-Agent": "EIESPipeline/1.0", "Accept": "application/json"})

# corrections manual
CORRECTIONS = [
    {"entreprise": "EDF",            "wikidata_qid_force": "Q109231",  "siren_force": "552081317"},
    {"entreprise": "SNCF",           "wikidata_qid_force": "Q42182",   "siren_force": "552049447"},
    {"entreprise": "Véolia",         "wikidata_qid_force": "Q537490"},
    {"entreprise": "Setec",          "wikidata_qid_force": "Q3488650"},
    {"entreprise": "Saint-Gobain",   "wikidata_qid_force": "Q209226"},
    {"entreprise": "Dassault Aviation","wikidata_qid_force": "Q490134"},
    {"entreprise": "STMicroelectronics","wikidata_qid_force": "Q182821"},
    {"entreprise": "McPhy Energy",   "wikidata_search": "McPhy Energy"},
    {"entreprise": "Arttic",         "wikidata_search": "Arttic"},
]

COLS_WIKI = ["Entreprise_recherchee","Label_Wikidata","Wikidata_QID","SIREN_wikidata","Description_Wikidata",
    "Resume_activite","Industries","InstanceOf_QIDs","InstanceOf_Labels","Forme_juridique","Type_structure",
    "Pays","Siege","Chiffre_affaires","Chiffre_affaires_devise","Chiffre_affaires_date","Employes",
    "Employes_date","Site_officiel","Wikipedia_FR","Wikipedia_EN"]
COLS_INSEE = ["Categorie_finale","Source_categorie","Match_INSEE_fiabilite","Score_margin_INSEE",
    "Raisons_match_INSEE","Match_INSEE_site_exact","Requetes_INSEE","Nb_candidats_INSEE","SIREN",
    "SIRET_siege","Nom_complet_INSEE","Raison_sociale","Code_juridique","Categorie_INSEE","Score_match_INSEE",
    "Code_NAF","Libelle_NAF","Tranche_effectif","Adresse","Code_postal","Commune","Date_creation","Etat_administratif"]
OUTPUT_COLS = ["ID"] + COLS_WIKI + COLS_INSEE

# Wikidata helpers

def get_with_retry(url, params=None, retries=4):
    for a in range(1, retries+1):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200: return r
            if r.status_code in (429,500,502,503,504):
                time.sleep(1.8**a); continue
            r.raise_for_status()
        except requests.exceptions.RequestException:
            if a == retries: return None
            time.sleep(1.8**a)
    return None

def wd_get(qid):
    r = get_with_retry(WD_API, {"action":"wbgetentities","ids":qid,"props":"claims|descriptions|labels|aliases|sitelinks","languages":"fr|en","sitefilter":"frwiki|enwiki","format":"json"})
    return r.json()["entities"].get(qid,{}) if r else {}

def wd_search(q, limit=8):
    for lang in ("fr","en"):
        r = get_with_retry(WD_API, {"action":"wbsearchentities","search":q,"language":lang,"format":"json","limit":limit})
        if r:
            results = r.json().get("search",[])
            if results: return results
    return []

def wd_labels(qids, lang="fr"):
    qids = [q for q in qids if q]
    if not qids: return {}
    out = {}
    for i in range(0,len(qids),50):
        r = get_with_retry(WD_API, {"action":"wbgetentities","ids":"|".join(qids[i:i+50]),"props":"labels","languages":f"{lang}|en","format":"json"})
        if r:
            for q in qids[i:i+50]:
                e = r.json()["entities"].get(q,{})
                out[q] = e.get("labels",{}).get(lang,{}).get("value") or e.get("labels",{}).get("en",{}).get("value") or q
    return out

def claims(entity, prop): return entity.get("claims",{}).get(prop,[])
def item_ids(claims):
    ids=[]
    for c in claims:
        v=c.get("mainsnak",{}).get("datavalue",{}).get("value",{})
        if isinstance(v,dict) and v.get("id"): ids.append(v["id"])
    return list(dict.fromkeys(ids))

def first_url(claims):
    for c in claims:
        v=c.get("mainsnak",{}).get("datavalue",{}).get("value")
        if isinstance(v,str) and v.strip(): return v.strip()
    return ""

def str_val(claims):
    for c in claims:
        v=c.get("mainsnak",{}).get("datavalue",{}).get("value")
        if isinstance(v,str) and v.strip(): return v.strip()
    return ""

def best_qty(claims):
    cand=[]
    for c in claims:
        dv=c.get("mainsnak",{}).get("datavalue",{}); v=dv.get("value",{})
        if not isinstance(v,dict): continue
        amt=v.get("amount")
        if amt is None: continue
        try: amt=float(str(amt).replace("+",""))
        except: continue
        rank={"preferred":2,"normal":1}.get(c.get("rank"),0)
        p585=c.get("qualifiers",{}).get("P585",[])
        t=p585[0].get("datavalue",{}).get("value",{}).get("time","").replace("+","").split("T")[0] if p585 else None
        cand.append((rank,t or "0000-00-00",amt,v.get("unit","1")))
    if not cand: return None
    cand.sort(reverse=True)
    return {"amount":cand[0][2],"unit":cand[0][3],"date":cand[0][1] if cand[0][1]!="0000-00-00" else None}

def wiki_summary(title,lang="fr"):
    if not title: return ""
    try:
        r=get_with_retry(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title,safe='')}")
        if r: e=r.json().get("extract",""); return e.strip() if isinstance(e,str) else ""
    except: pass
    return ""

# Scoring

ORG={"Q783794","Q4830453","Q43229","Q167037","Q891723","Q163740","Q6881511"}
def score_candidate(name, cand, entity):
    t,l,d=(s.strip().lower() for s in [name,cand.get("label",""),cand.get("description","")])
    s=0
    if l==t: s+=12
    elif t in l: s+=5
    elif l in t: s+=4
    elif any(w in l for w in t.split() if len(w)>4): s+=2
    if any(k in d for k in {"album","film","commune","chanson","personnage","acteur","actrice","footballeur","musicien","homme politique","politicien","écrivain","artiste","village","rivière","montagne","prénom"}): s-=10
    p31=set(item_ids(claims(entity,"P31")))
    if p31&ORG: s+=10
    if claims(entity,"P452"): s+=3
    if claims(entity,"P1454"): s+=3
    ed=(entity.get("descriptions",{}).get("fr",{}).get("value","") or entity.get("descriptions",{}).get("en",{}).get("value","")).lower()
    if ed: s+=1
    if any(w in ed for w in ("entreprise","société","company","corporation","groupe")): s+=4
    return s

def find_qid(name):
    cands=wd_search(name)
    seen,scored=[],[]
    for c in cands:
        q=c["id"]
        if q in seen: continue
        seen.append(q)
        e=wd_get(q)
        sc=score_candidate(name,c,e)
        scored.append((sc,q,e))
    scored.sort(key=lambda x:x[0],reverse=True)
    if not scored or scored[0][0]<3: return None,None
    return scored[0][1],scored[0][2]

def enrich_wd(name,qid,entity):
    cache={}
    def labels_for(qids):
        qids=[q for q in qids if q]; missing=[q for q in qids if q not in cache]
        if missing: cache.update(wd_labels(missing))
        return [cache[q] for q in qids if q in cache]
    desc=entity.get("descriptions",{}).get("fr",{}).get("value","") or entity.get("descriptions",{}).get("en",{}).get("value","") or ""
    label=entity.get("labels",{}).get("fr",{}).get("value","") or entity.get("labels",{}).get("en",{}).get("value","") or name
    tf=entity.get("sitelinks",{}).get("frwiki",{}).get("title","")
    te=entity.get("sitelinks",{}).get("enwiki",{}).get("title","")
    ws=wiki_summary(tf) or wiki_summary(te,"en") or desc
    p31=item_ids(claims(entity,"P31"))
    rev=best_qty(claims(entity,"P2139"))
    emp=best_qty(claims(entity,"P1128"))
    siren=str_val(claims(entity,"P1297"))
    if not siren:
        v=str_val(claims(entity,"P3608"))
        m=re.match(r'^FR\d{2}(\d{9})$',v.strip().upper()) if v else None
        if m: siren=m.group(1)
    return {
        "Entreprise_recherchee":name,"Label_Wikidata":label,"Wikidata_QID":qid,"SIREN_wikidata":siren,
        "Description_Wikidata":desc,"Resume_activite":ws,"Industries":"; ".join(labels_for(item_ids(claims(entity,"P452")))),
        "InstanceOf_QIDs":"; ".join(p31),"InstanceOf_Labels":"; ".join(labels_for(p31)),
        "Forme_juridique":"; ".join(labels_for(item_ids(claims(entity,"P1454")))),
        "Type_structure":"","Pays":"; ".join(labels_for(item_ids(claims(entity,"P17")))),
        "Siege":"; ".join(labels_for(item_ids(claims(entity,"P159")))),
        "Chiffre_affaires":rev["amount"] if rev else "","Chiffre_affaires_devise":"",
        "Chiffre_affaires_date":rev["date"] if rev else "","Employes":emp["amount"] if emp else "",
        "Employes_date":emp["date"] if emp else "","Site_officiel":first_url(claims(entity,"P856")),
        "Wikipedia_FR":f"https://fr.wikipedia.org/wiki/{quote(tf.replace(' ','_'))}" if tf else "",
        "Wikipedia_EN":f"https://en.wikipedia.org/wiki/{quote(te.replace(' ','_'))}" if te else "",
    }

# INSEE helpers

def code_to_cat(code):
    try: n=int(str(code).strip())
    except: return ""
    if 1000<=n<=1999: return "Organisme public"
    if 2000<=n<=2999: return "Organisme privé"
    if 3000<=n<=6999: return "Entreprise privée"
    if 7000<=n<=7499: return "Entreprise publique"
    if 7500<=n<=8999: return "Organisme public"
    if 9100<=n<=9199: return "Organisme public"
    if 9200<=n<=9399: return "Association"
    if 9900<=n<=9999: return "Organisme privé"
    return ""

def safe_str(x): return "" if x is None else str(x).strip()
CATS={"Entreprise privée","Entreprise publique","Association","Organisme public","Organisme privé"}

def search_insee(siren):
    siren=re.sub(r"\D","",siren)
    if len(siren)!=9: return None
    try:
        r=requests.get(INSEE_API,params={"q":siren,"page":1,"per_page":1},timeout=20)
        r.raise_for_status()
        res=r.json().get("results",[])
        return res[0] if res else None
    except: return None

def search_text(q,limit=5):
    try:
        r=requests.get(INSEE_API,params={"q":q,"page":1,"per_page":limit},timeout=20)
        r.raise_for_status()
        return r.json().get("results",[])
    except: return []

def build_insee_row(name,best,reliability,score,queries):
    sd=best.get("siege") or {}
    cj=(best.get("nature_juridique") or best.get("categorie_juridique") or best.get("forme_juridique")
        or best.get("code_juridique") or sd.get("nature_juridique",""))
    cat=code_to_cat(str(cj))
    return {"Categorie_finale":cat if cat in CATS else "Non déterminé","Source_categorie":"INSEE_correction",
        "Match_INSEE_fiabilite":reliability,"Score_margin_INSEE":"","Raisons_match_INSEE":"correction_manuelle",
        "Match_INSEE_site_exact":"Non","Requetes_INSEE":queries,"Nb_candidats_INSEE":1,
        "SIREN":safe_str(best.get("siren","")),"SIRET_siege":safe_str(sd.get("siret","")),
        "Nom_complet_INSEE":safe_str(best.get("nom_complet","")),"Raison_sociale":safe_str(best.get("nom_raison_sociale","")),
        "Code_juridique":str(cj),"Categorie_INSEE":cat,"Score_match_INSEE":score,
        "Code_NAF":safe_str(sd.get("activite_principale","")),"Libelle_NAF":safe_str(sd.get("libelle_activite_principale","")),
        "Tranche_effectif":safe_str(best.get("tranche_effectif_salarie","")),"Adresse":safe_str(sd.get("adresse","")),
        "Code_postal":safe_str(sd.get("code_postal","")),"Commune":safe_str(sd.get("commune","")),
        "Date_creation":safe_str(best.get("date_creation","")),"Etat_administratif":safe_str(best.get("etat_administratif",""))}

def empty_insee():
    return {k:"" for k in COLS_INSEE} | {"Categorie_finale":"Non déterminé","Source_categorie":"erreur"}

def fetch_insee(name,wiki_data,siren_force=""):
    if siren_force:
        best=search_insee(siren_force)
        if best: return build_insee_row(name,best,"high",1.0,f"siren_force:{siren_force}")
    siren_wd=safe_str(wiki_data.get("SIREN_wikidata",""))
    if siren_wd:
        best=search_insee(siren_wd)
        if best: return build_insee_row(name,best,"high",1.0,f"siren_wikidata:{siren_wd}")
    label=safe_str(wiki_data.get("Label_Wikidata","")) or name
    queries=[label,name]
    siege=safe_str(wiki_data.get("Siege",""))
    if siege: queries.append(f"{label} {siege}")
    for q in dict.fromkeys(queries):
        res=search_text(q)
        if res:
            best=res[0]
            return build_insee_row(name,best,"medium",0.5,q)
        time.sleep(0.5)
    return empty_insee()

# Output tables

def rebuild_tables(df_all):
    df_insee=df_all[df_all["SIREN"].str.strip().ne("")][[c for c in ["SIREN","SIRET_siege","Nom_complet_INSEE",
        "Raison_sociale","Code_juridique","Categorie_INSEE","Code_NAF","Libelle_NAF","Tranche_effectif",
        "Adresse","Code_postal","Commune","Date_creation","Etat_administratif"] if c in df_all.columns]]
    df_insee=df_insee.drop_duplicates(subset=["SIREN"],keep="last").reset_index(drop=True)
    df_insee.to_csv(FILE_INSEE,index=False,encoding="utf-8-sig")

    MANUAL=["Wikidata_QID_valide","SIREN_valide","Categorie_juridique_valide","Secteur_predicted","Secteur_valide"]
    df_pil=pd.DataFrame({"Entreprise_recherchee":df_all["Entreprise_recherchee"],"Wikidata_QID":df_all["Wikidata_QID"],
        "Match_QID_confiance":"correction","Wikidata_QID_valide":"","SIREN":df_all["SIREN"],
        "Match_SIREN_confiance":df_all["Match_INSEE_fiabilite"],"SIREN_valide":"",
        "Categorie_juridique_predicted":df_all["Categorie_finale"],"Categorie_juridique_valide":"",
        "Source_categorie":df_all["Source_categorie"],"Secteur_predicted":"","Secteur_valide":"",
        "Score_match_INSEE":df_all["Score_match_INSEE"],"Score_margin_INSEE":df_all["Score_margin_INSEE"],
        "Raisons_match_INSEE":df_all["Raisons_match_INSEE"],"Requetes_INSEE":df_all["Requetes_INSEE"]})
    if os.path.exists(FILE_PILOTAGE):
        ex=pd.read_csv(FILE_PILOTAGE,dtype=str).fillna("")
        ex=ex[["Entreprise_recherchee"]+[c for c in MANUAL if c in ex.columns]]
        df_pil=df_pil.merge(ex,on="Entreprise_recherchee",how="left",suffixes=("","_ex"))
        for c in MANUAL:
            ex_c=f"{c}_ex"
            if ex_c in df_pil.columns:
                m=df_pil[ex_c].str.strip().ne("")
                df_pil.loc[m,c]=df_pil.loc[m,ex_c]; df_pil.drop(columns=[ex_c],inplace=True)
    df_pil.to_csv(FILE_PILOTAGE,index=False,encoding="utf-8-sig")

# Main

if not os.path.exists(FILE_FINAL):
    raise FileNotFoundError(f"Run script 03 first — {FILE_FINAL} not found")

df=pd.read_csv(FILE_FINAL,dtype=str).fillna("")
for c in OUTPUT_COLS:
    if c not in df.columns: df[c]=""
print(f"{len(df)} lignes chargées, {len(CORRECTIONS)} corrections à appliquer")

for corr in CORRECTIONS:
    name=corr["entreprise"]; qid_f=corr.get("wikidata_qid_force","")
    search=corr.get("wikidata_search",name); siren_f=corr.get("siren_force","")
    is_new=name not in df["Entreprise_recherchee"].values
    print(f"\n{'AJOUT' if is_new else 'CORRECTION'}: {name}")

    if qid_f:
        entity=wd_get(qid_f); qid=qid_f
        print(f"  Wikidata direct → {qid}")
    else:
        qid,entity=find_qid(search)
        print(f"  Wikidata recherche → {qid or 'aucun'}")
    wiki_data=enrich_wd(name,qid,entity) if qid and entity else {c:"" for c in COLS_WIKI}|{"Entreprise_recherchee":name}
    time.sleep(0.3)

    print(f"  INSEE...")
    insee_data=fetch_insee(name,wiki_data,siren_force=siren_f)
    time.sleep(1.0)

    full={"ID":str(uuid.uuid4()),**wiki_data,**insee_data}
    for c in OUTPUT_COLS:
        if c not in full: full[c]=""
    if is_new:
        df=pd.concat([df,pd.DataFrame([full])[OUTPUT_COLS]],ignore_index=True)
    else:
        idx=df.index[df["Entreprise_recherchee"]==name][0]
        for c,v in full.items():
            if c in df.columns: df.at[idx,c]=safe_str(v)

df[OUTPUT_COLS].to_csv(FILE_FINAL,index=False,encoding="utf-8-sig")
rebuild_tables(df)
print(f"\nTerminé — {FILE_FINAL} mis à jour")
