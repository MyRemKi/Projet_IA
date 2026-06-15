import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

FICHIER_ENTREE = "heart_attack_china.csv"
FICHIER_SORTIE = "heart_attack_china_clean.csv"

print("=" * 60)
print("NETTOYAGE DU DATASET heart_attack_china.csv")
print("=" * 60)

df = pd.read_csv(FICHIER_ENTREE)
print(f"\n[1] Chargement  →  {df.shape[0]:,} lignes  |  {df.shape[1]} colonnes")

nan_par_col = df.isnull().sum()
nan_total   = nan_par_col.sum()

str_cols = df.select_dtypes(include=["object", "str"]).columns
vide_par_col = pd.Series(
    {col: (df[col].astype(str).str.strip() == "").sum() for col in str_cols}
)
vide_total = vide_par_col.sum()

print(f"\n[2] Diagnostic avant nettoyage :")
print(f"    • Valeurs NaN       : {nan_total:,}")
if nan_total > 0:
    print("      Détail par colonne :")
    for col, n in nan_par_col[nan_par_col > 0].items():
        print(f"        - {col:<30} {n:>8,} NaN")

print(f"    • Valeurs vides/blanches : {vide_total:,}")
if vide_total > 0:
    print("      Détail par colonne :")
    for col, n in vide_par_col[vide_par_col > 0].items():
        print(f"        - {col:<30} {n:>8,} vide(s)")

lignes_avant = len(df)

print("\n[3] Nettoyage en cours …")

for col in str_cols:
    df[col] = df[col].astype(str).str.strip().replace("", pd.NA)

df_clean = df.dropna()

lignes_apres    = len(df_clean)
lignes_retirees = lignes_avant - lignes_apres

print(f"\n[4] Résultat :")
print(f"    • Lignes avant   : {lignes_avant:>10,}")
print(f"    • Lignes retirées: {lignes_retirees:>10,}  ({lignes_retirees / lignes_avant * 100:.2f} %)")
print(f"    • Lignes après   : {lignes_apres:>10,}")

nan_restants   = df_clean.isnull().sum().sum()
vides_restants = sum(
    (df_clean[c].astype(str).str.strip() == "").sum()
    for c in df_clean.select_dtypes(include=["object", "str"]).columns
)
print(f"\n[5] Vérification post-nettoyage :")
print(f"    • NaN restants          : {nan_restants}")
print(f"    • Valeurs vides restantes: {vides_restants}")

if nan_restants == 0 and vides_restants == 0:
    print("    ✓ Dataset propre — aucune valeur manquante.")
else:
    print("    ✗ Des valeurs manquantes subsistent !")

df_clean.to_csv(FICHIER_SORTIE, index=False)
print(f"\n[6] Fichier sauvegardé → {FICHIER_SORTIE}")
print("=" * 60)
