import openpyxl
import pandas as pd

INPUT  = "data/BDD Entreprises.xlsx"
OUTPUT = "data/entreprises_clean.csv"

wb = openpyxl.load_workbook(INPUT, read_only=True)
ws = wb["Brouillon 2"]

entreprises = []
for row in ws.iter_rows(min_row=2, max_col=1, values_only=True):
    val = row[0]
    if val is not None and str(val).strip():
        entreprises.append(str(val).strip())

df = pd.DataFrame({"Entreprise": entreprises})
df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print(f"{len(df)} entreprises exportees -> {OUTPUT}")
