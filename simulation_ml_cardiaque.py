"""
=============================================================
  SIMULATION ML — HEART ATTACK RISK CHINA
  Programme 2 : Prédiction interactive du risque cardiaque
=============================================================
Modele  : Random Forest (n_estimators=150, max_depth=12)
          Rapide, performant sur donnees tabulaires, explicable
Dataset : heart_attack_china.csv (CSV original brut)
Cible   : Score clinique ACC/AHA reconstruit
          (Heart_Attack original = aleatoire → inutilisable)
=============================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Wedge, Circle
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix


# 1.  CONSTANTES


DATASET_PATH = "heart_attack_china.csv"

ORDINAL_MAPS = {
"Cholesterol_Level":      {"Low": 0, "Normal": 1, "High": 2},
    "Physical_Activity":      {"Low": 0, "Medium": 1, "High": 2},
"Stress_Level":           {"Low": 0, "Medium": 1, "High": 2},
"Income_Level":           {"Low": 0, "Middle": 1, "High": 2},
"Education_Level":        {"Primary": 0, "Secondary": 1, "Higher": 2},
"Air_Pollution_Exposure": {"Low": 0, "Medium": 1, "High": 2},
"Diet_Score":             {"Poor": 0, "Moderate": 1, "Healthy": 2},
"Healthcare_Access":      {"Poor": 0, "Moderate": 1, "Good": 2},
"Hospital_Availability":  {"Low": 0, "Medium": 1, "High": 2},
    "Alcohol_Consumption":    {"No": 0, "Yes": 1},
}

BINARY_YES_NO = [
"Hypertension", "Diabetes", "Obesity",
"Family_History_CVD", "Chronic_Kidney_Disease","Previous_Heart_Attack", "TCM_Use",]

NOMINAL_COLS = ["Gender", "Smoking_Status", "Rural_or_Urban",
                "Region", "Employment_Status"]
# Regles one-hot (drop_first=True, categorie de reference indiquee)
OH_RULES = {
    "Gender":            {"drop": "Female",     "cols": {"Male":       "Gender_Male"}},
    "Smoking_Status":    {"drop": "Non-Smoker", "cols": {"Smoker":     "Smoking_Status_Smoker"}},
    "Rural_or_Urban":    {"drop": "Rural",      "cols": {"Urban":      "Rural_or_Urban_Urban"}},
    "Region":            {"drop": "Central",    "cols": {
                              "Eastern":  "Region_Eastern",
                              "Northern": "Region_Northern",
                              "Southern": "Region_Southern",
                              "Western":  "Region_Western"}},
    "Employment_Status": {"drop": "Employed",   "cols": {
                              "Retired":    "Employment_Status_Retired",
                              "Unemployed": "Employment_Status_Unemployed"}},
}

# 2.  SCORE CLINIQUE ACC/AHA
def compute_clinical_score(row):
    s = 0
    age = int(row.get("Age", 50))
    if age >= 65:   s += 3
    elif age >= 55: s += 2
    elif age >= 45: s += 1
    def yn(k): return str(row.get(k, "No")) in ("Yes", "1", "True")
    if yn("Hypertension"):s += 3
    if yn("Diabetes"): s += 2
    if str(row.get("Smoking_Status", "Non-Smoker")) == "Smoker": s += 2
    if yn("Obesity"): s += 1
    if yn("Family_History_CVD"):s+= 2
    if yn("Previous_Heart_Attack"):s+=4
    if yn("Chronic_Kidney_Disease"):s += 2
    if str(row.get("Cholesterol_Level", "Normal"))== "High":s += 2
    if str(row.get("Physical_Activity", "Medium")) =="Low": s += 1
    if str(row.get("Stress_Level", "Low"))== "High": s += 1
    bp = float(row.get("Blood_Pressure", 120))
    if bp >= 140:   s += 2
    elif bp >= 130: s += 1
    return s



# 3.  CHARGEMENT & PREPARATION
def load_and_prepare(path: str):
    df = pd.read_csv(path)
    # Compatibilite pandas 1.x → 3.x / Python 3.9 → 3.14
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).replace("nan", float("nan"))

    df.drop(columns=["Patient_ID", "Province"], inplace=True, errors="ignore")
    # Imputation Education_Level (~25% manquants) par mode par region
    mode_edu = df.groupby("Region")["Education_Level"].transform(
        lambda x: x.mode()[0] if not x.mode().empty else "Secondary"
    )
    df["Education_Level"] = df["Education_Level"].fillna(mode_edu)
    # Cible clinique (percentile 84 ≈ 16% positifs)
    df["_clinical"] = df.apply(compute_clinical_score, axis=1)
    threshold = df["_clinical"].quantile(0.84)
    df["HA_Clinical"] = (df["_clinical"] >= threshold).astype(int)

    # Encodages
    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    for col in BINARY_YES_NO:
        if col in df.columns:
            df[col] = (df[col] == "Yes").astype(int)
    df = pd.get_dummies(df, columns=NOMINAL_COLS, drop_first=True)

    df.drop(columns=["Heart_Attack", "_clinical"], inplace=True, errors="ignore")
    df = df.fillna(df.median(numeric_only=True))

    features = [c for c in df.columns if c != "HA_Clinical"]
    return df[features], df["HA_Clinical"], features

# 4.  ENTRAINEMENT — Random Forest uniquement
def train_model(X, y, sample_size=8_000):
    """
    Random Forest : meilleur compromis vitesse / performance / explicabilite
    sur donnees tabulaires medicales. 8 000 patients suffisent pour converger.
    """
    idx = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
    Xs, ys = X.iloc[idx], y.iloc[idx]

    X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.2, random_state=42, stratify=ys)
    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_te_s  = scaler.transform(X_te)

    rf = RandomForestClassifier(
        n_estimators=150,# bon equilibre entre la precision et la vitesse
        max_depth=12,# assez profond pour capturer les interactions
        min_samples_leaf=5,# evite le sur-apprentissage
        class_weight="balanced", # gere le desequilibre des classes
        random_state=42,
        n_jobs=-1 # utilise tous les coeurs CPU
        )
    print("  Entraînement Random Forest...", end=" ", flush=True)
    rf.fit(X_tr_s, y_tr)

    proba = rf.predict_proba(X_te_s)[:, 1]
    pred  = rf.predict(X_te_s)
    results = {
        "accuracy": accuracy_score(y_te, pred),
        "f1":       f1_score(y_te, pred),
        "auc":      roc_auc_score(y_te, proba),
        "cm":       confusion_matrix(y_te, pred),
    }
    print(f"Acc={results['accuracy']:.3f}  F1={results['f1']:.3f}  AUC={results['auc']:.3f}")
    importances = pd.Series(
        rf.feature_importances_, index=X_tr.columns
    ).sort_values(ascending=False)
    return rf, scaler, results, importances, list(X_tr.columns)



# 5.  STYLE
BG_APP  = "#1e1e2e"
BG_FRAME="#2a2a3e"
FG_TEXT= "#cdd6f4"
ACCENT = "#89b4fa"
BTN_BG="#313244"
RED_HA = "#f38ba8"
GREEN_OK ="#a6e3a1"
YELL= "#f9e2af"
plt.rcParams.update({"figure.facecolor":"#1e1e2e","axes.facecolor":   "#2a2a3e",
    "axes.edgecolor":"#585b70","axes.labelcolor":  "#cdd6f4",
    "xtick.color": "#cdd6f4","ytick.color":"#cdd6f4","text.color":"#cdd6f4","grid.color":"#45475a",
    "grid.alpha":0.4,})
# 6.INTERFACE
class SimApp(tk.Tk):
    def __init__(self, model, scaler, results, importances, feature_names):
        super().__init__()
        self.model= model
        self.scaler= scaler
        self.results= results
        self.importances= importances
        self.feature_names= feature_names
        self.title("🫀Heart Attack Risk — Simulation ML")
        self.configure(bg=BG_APP)
        self.state("zoomed")
        self._build_ui()

    
    def _build_ui(self):
        #  Header ─
        hdr = tk.Frame(self, bg="#181825")
        hdr.pack(fill="x")
        tk.Label(hdr,
                 text="🫀  SIMULATEUR DE RISQUE CARDIAQUE — Random Forest · Heart Attack China",
                 bg="#181825", fg=ACCENT,
                 font=("Segoe UI", 13, "bold"), pady=9).pack()

        body = tk.Frame(self, bg=BG_APP)
        body.pack(fill="both", expand=True)

        #  Panneau patient (gauche) — largeur fixe 300px ─
        left_outer = tk.Frame(body, bg=BG_FRAME, width=300)
        left_outer.pack(side="left", fill="y", padx=(8, 4), pady=8)
        left_outer.pack_propagate(False)

        tk.Label(left_outer, text="👤  PROFIL PATIENT",
                 bg=BG_FRAME, fg=ACCENT,
                 font=("Segoe UI", 11, "bold")).pack(pady=(10, 2))

        # Séparateur
        tk.Frame(left_outer, bg=ACCENT, height=1).pack(fill="x", padx=12, pady=(0, 6))
        #  Zone scrollable (canvas + scrollbar) ─
        scroll_frame = tk.Frame(left_outer, bg=BG_FRAME)
        scroll_frame.pack(fill="both", expand=True)

        canvas_scroll = tk.Canvas(scroll_frame, bg=BG_FRAME,
                                  highlightthickness=0, bd=0)
        scrollbar     = tk.Scrollbar(scroll_frame, orient="vertical",
                                     command=canvas_scroll.yview)
        self._inner   = tk.Frame(canvas_scroll, bg=BG_FRAME)

        self._inner.bind(
            "<Configure>",
            lambda e: canvas_scroll.configure(
                scrollregion=canvas_scroll.bbox("all"))
        )

        canvas_scroll.create_window((0, 0), window=self._inner, anchor="nw")
        canvas_scroll.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        canvas_scroll.pack(side="left", fill="both", expand=True)

        # Molette souris
        canvas_scroll.bind_all("<MouseWheel>",
            lambda e: canvas_scroll.yview_scroll(
                int(-1 * (e.delta / 120)), "units"))

        #  Paramètres patient ─
        self.params = {}
        PARAMS = [
            ("Âge",     "Age",                 "spin",  18, 90, 55),
            ("Pression artérielle",  "Blood_Pressure",         "spin",  90, 180, 130),
            ("Score CVD (brut)",    "CVD_Risk_Score",         "spin",  10, 99, 50),
            ("Sexe","Gender",              "combo", ["Male", "Female"], "Male"),
            ("Tabagisme",           "Smoking_Status",       "combo", ["Non-Smoker", "Smoker"], "Non-Smoker"),
            ("Hypertension",      "Hypertension",       "combo", ["No", "Yes"], "No"),
            ("Diabète",              "Diabetes",             "combo", ["No", "Yes"], "No"),
            ("Obésité",           "Obesity",            "combo", ["No", "Yes"], "No"),
            ("Cholestérol",           "Cholesterol_Level",    "combo", ["Low", "Normal", "High"], "Normal"),
            ("Pollution Air",         "Air_Pollution_Exposure", "combo", ["Low", "Medium", "High"], "Low"),
            ("Activité physique",     "Physical_Activity",      "combo", ["Low", "Medium", "High"], "Medium"),
            ("Alimentation",          "Diet_Score",             "combo", ["Poor", "Moderate", "Healthy"], "Moderate"),
            ("Stress",                "Stress_Level",           "combo", ["Low", "Medium", "High"], "Low"),
            ("Alcool",                "Alcohol_Consumption",    "combo", ["No", "Yes"], "No"),
            ("Antécédents familiaux", "Family_History_CVD",     "combo", ["No", "Yes"], "No"),
            ("Accès aux soins",   "Healthcare_Access",      "combo", ["Poor", "Moderate", "Good"], "Moderate"),
            ("Rural / Urbain",     "Rural_or_Urban",       "combo", ["Rural", "Urban"], "Urban"),
            ("Région",           "Region",               "combo", ["Central", "Eastern", "Northern", "Southern", "Western"], "Eastern"),
            ("Hôpital disponible",   "Hospital_Availability", "combo", ["Low", "Medium", "High"], "Medium"),
            ("MTC",                   "TCM_Use",                "combo", ["No", "Yes"], "No"),
            ("Emploi",              "Employment_Status",     "combo", ["Employed", "Retired", "Unemployed"], "Employed"),
            ("Éducation",         "Education_Level",        "combo", ["Primary", "Secondary", "Higher"], "Secondary"),
            ("Revenu",              "Income_Level",     "combo", ["Low", "Middle", "High"], "Middle"),
            ("Maladie rénale",     "Chronic_Kidney_Disease","combo", ["No", "Yes"], "No"),
            ("ATCD crise cardiaque",  "Previous_Heart_Attack",  "combo", ["No", "Yes"], "No"),
        ]

        for row in PARAMS:
            label, key, kind = row[0], row[1], row[2]
            frm = tk.Frame(self._inner, bg=BG_FRAME)
            frm.pack(fill="x", padx=10, pady=(4, 0))
            tk.Label(frm, text=label, bg=BG_FRAME, fg=FG_TEXT,
                     font=("Segoe UI", 8), width=20, anchor="w").pack(side="left")
            var = tk.StringVar()
            if kind == "spin":
                lo, hi, default = row[3], row[4], row[5]
                var.set(str(default))
                tk.Spinbox(frm, from_=lo, to=hi, textvariable=var,
                           width=8, bg=BTN_BG, fg=FG_TEXT,
                           insertbackground=FG_TEXT,
                           relief="flat").pack(side="left", padx=(4, 0))
            else:
                choices, default = row[3], row[4]
                var.set(default)
                ttk.Combobox(frm, textvariable=var, values=choices,
                             state="readonly", width=14).pack(side="left", padx=(4, 0))
            self.params[key] = var

        # Séparateur
        tk.Frame(self._inner, bg="#45475a", height=1).pack(
            fill="x", padx=10, pady=(12, 4))

        #  Bouton PRÉDIRE — dans la zone scrollable 
        tk.Button(
            self._inner,
            text="🔍  PRÉDIRE LE RISQUE",
            command=self.predict,
            bg=ACCENT, fg="#1e1e2e",
            font=("Segoe UI", 11, "bold"),
            relief="flat", cursor="hand2", pady=10
        ).pack(fill="x", padx=10, pady=(4, 12))

        #  Zone graphiques (centre) 
        center = tk.Frame(body, bg=BG_APP)
        center.pack(side="left", fill="both", expand=True, padx=4, pady=8)

        top_row = tk.Frame(center, bg=BG_APP)
        top_row.pack(fill="x")

        # Jauge
        self.fig_gauge = plt.Figure(figsize=(4.2, 3.4))
        self.cv_gauge  = FigureCanvasTkAgg(self.fig_gauge, top_row)
        self.cv_gauge.get_tk_widget().pack(side="left", padx=4)

        # Barres top features
        self.fig_feat = plt.Figure(figsize=(5.5, 3.4))
        self.cv_feat  = FigureCanvasTkAgg(self.fig_feat, top_row)
        self.cv_feat.get_tk_widget().pack(side="left", padx=4, fill="both", expand=True)

        bot_row = tk.Frame(center, bg=BG_APP)
        bot_row.pack(fill="both", expand=True, pady=(6, 0))

        # Contribution patient
        self.fig_contrib = plt.Figure(figsize=(5, 3.8))
        self.cv_contrib  = FigureCanvasTkAgg(self.fig_contrib, bot_row)
        self.cv_contrib.get_tk_widget().pack(side="left", fill="both", expand=True, padx=4)

        # Matrice de confusion
        self.fig_cm = plt.Figure(figsize=(4, 3.8))
        self.cv_cm  = FigureCanvasTkAgg(self.fig_cm, bot_row)
        self.cv_cm.get_tk_widget().pack(side="left", fill="both", expand=True, padx=4)

        #  Panneau résultats (droite)
        right = tk.Frame(body, bg=BG_FRAME, width=240)
        right.pack(side="right", fill="y", padx=(4, 8), pady=8)
        right.pack_propagate(False)

        tk.Label(right, text="📈  PERFORMANCES",
                 bg=BG_FRAME, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(pady=(14, 6))
        tk.Frame(right, bg=ACCENT, height=1).pack(fill="x", padx=10, pady=(0, 8))

        self.fig_perf = plt.Figure(figsize=(2.4, 2.8))
        self.cv_perf  = FigureCanvasTkAgg(self.fig_perf, right)
        self.cv_perf.get_tk_widget().pack(fill="x", padx=6)

        tk.Frame(right, bg="#45475a", height=1).pack(fill="x", padx=10, pady=8)

        self.lbl_result = tk.Label(
            right,
            text="← Remplir le profil\net cliquer Prédire",
            bg=BG_FRAME, fg=FG_TEXT,
            font=("Segoe UI", 10),
            wraplength=220, justify="center")
        self.lbl_result.pack(pady=8, padx=8)

        # Importance globale (top 10)
        tk.Frame(right, bg="#45475a", height=1).pack(fill="x", padx=10, pady=(4, 8))
        tk.Label(right, text="🏆  Top 10 variables globales",
                 bg=BG_FRAME, fg=ACCENT,
                 font=("Segoe UI", 8, "bold")).pack()
        self.fig_imp = plt.Figure(figsize=(2.4, 3.2))
        self.cv_imp  = FigureCanvasTkAgg(self.fig_imp, right)
        self.cv_imp.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=4)

        # Affichage initial
        self._draw_perf_table()
        self._draw_gauge(0.0)
        self._draw_global_importance()
        self._draw_cm_empty()

    
    # Construction du vecteur patient
    def _build_vector(self):
        p = {k: v.get() for k, v in self.params.items()}
        self._clinical_score = compute_clinical_score(p)

        row = {
            "Age":int(p["Age"]),
            "Blood_Pressure": int(p["Blood_Pressure"]),
            "CVD_Risk_Score": int(p["CVD_Risk_Score"]),
        }
        for col, mapping in ORDINAL_MAPS.items():
            row[col] = mapping.get(p.get(col, ""), 0)
        for col in BINARY_YES_NO:
            row[col] = 1 if p.get(col, "No") == "Yes" else 0
        for orig_col, rules in OH_RULES.items():
            val = p.get(orig_col, rules["drop"])
            for cat, feat_name in rules["cols"].items():
                row[feat_name] = 1 if val == cat else 0

        vec = pd.DataFrame([{fn: row.get(fn, 0) for fn in self.feature_names}])
        return vec

    
    # Prédiction
    
    def predict(self):
        try:
            vec   = self._build_vector()
            vec_s = self.scaler.transform(vec)
            proba = self.model.predict_proba(vec_s)[0, 1]

            self._draw_gauge(proba)
            self._draw_feature_contrib(vec)
            self._draw_cm_highlight(proba)

            if proba >= 0.6:
                level, color = "⚠️  RISQUE ÉLEVÉ",RED_HA
            elif proba >= 0.35:
                level, color = "⚡  RISQUE MODÉRÉ",YELL
            else:
                level, color = "✅  RISQUE FAIBLE",GREEN_OK

            self.lbl_result.config(
                text=f"{level}\n\nProbabilité : {proba*100:.1f}%\n"
                     f"Score clinique : {self._clinical_score}",
                fg=color
            )
        except Exception as e:
            messagebox.showerror("Erreur", str(e))

    
    # Gauge semi-circulaire
    
    def _draw_gauge(self, proba):
        self.fig_gauge.clear()
        ax = self.fig_gauge.add_subplot(111, aspect="equal")
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-0.35, 1.45)
        ax.axis("off")

        for color, a0, a1 in [
            ("#a6e3a1", 180, 120),
            ("#f9e2af", 120, 60),
            ("#f38ba8", 60,  0),
        ]:
            ax.add_patch(Wedge((0, 0), 1.1, a1, a0, width=0.30,
                               facecolor=color, alpha=0.88))

        angle = 180 - proba * 180
        rad   = np.radians(angle)
        ax.annotate("", xy=(0.86 * np.cos(rad), 0.86 * np.sin(rad)),xytext=(0, 0),arrowprops=dict(arrowstyle="-|>", color="white",lw=2.8, mutation_scale=22))
        ax.add_patch(Circle((0, 0), 0.08, color="white", zorder=5))

        pct = proba * 100
        col = RED_HA if pct >= 60 else (YELL if pct >= 35 else GREEN_OK)
        ax.text(0, -0.18, f"{pct:.1f}%",ha="center", fontsize=22, fontweight="bold", color=col)
        ax.text(0,  1.32, "Probabilité de risque cardiaque",ha="center", fontsize=8.5, color=FG_TEXT)
        ax.text(-1.25, -0.15, "Faible", ha="center", fontsize=8, color=GREEN_OK)
        ax.text( 1.25, -0.15, "Élevé",  ha="center", fontsize=8, color=RED_HA)
        self.fig_gauge.tight_layout()
        self.cv_gauge.draw()

    
    # Top features globales du modèle
    
    def _draw_global_importance(self):
        self.fig_feat.clear()
        ax  = self.fig_feat.add_subplot(111)
        top = self.importances.head(15)

        # Noms courts pour lisibilité
        labels = (top.index
                  .str.replace("_", " ")
                  .str.replace("Status", "")
                  .str.replace("Level", "")
                  .str.replace("History", "Hist.")
                  .str.strip())

        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top)))[::-1]
        bars = ax.barh(labels[::-1], top.values[::-1],
                       color=colors, alpha=0.9, height=0.65)
        for bar, val in zip(bars, top.values[::-1]):
            ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=7.5, color=FG_TEXT)
        ax.set(title="Top 15 variables — importance globale (Random Forest)",
               xlabel="Importance (Gini)")
        ax.tick_params(axis="y", labelsize=8)
        self.fig_feat.tight_layout()
        self.cv_feat.draw()

    
    # Contribution des variables pour CE patient
    
    def _draw_feature_contrib(self, vec):
        self.fig_contrib.clear()
        ax  = self.fig_contrib.add_subplot(111)
        n   = 14
        top = self.importances.head(n)
        common = [f for f in top.index if f in vec.columns]
        if not common:
            ax.text(0.5, 0.5, "Pas de features communes",
                    ha="center", va="center", transform=ax.transAxes)
            self.cv_contrib.draw()
            return

        contrib = vec[common].values[0] * top.loc[common].values
        cs = pd.Series(contrib, index=common).sort_values()
        labels = (cs.index
                  .str.replace("_", " ")
                  .str.replace("Status", "")
                  .str.replace("Level", "")
                  .str.strip())
        colors = [RED_HA if v > 0 else GREEN_OK for v in cs.values]
        ax.barh(labels, cs.values, color=colors, alpha=0.85, height=0.65)
        ax.axvline(0, color="white", lw=0.9, alpha=0.6)
        ax.set(title="Contribution des variables pour ce patient",
               xlabel="Importance × valeur encodée")
        ax.tick_params(axis="y", labelsize=8)
        self.fig_contrib.tight_layout()
        self.cv_contrib.draw()

    
    # Matrice de confusion (évaluation sur jeu de test)
    
    def _draw_cm_empty(self):
        self._draw_cm_matrix(None)

    def _draw_cm_highlight(self, proba):
        self._draw_cm_matrix(proba)

    def _draw_cm_matrix(self, proba):
        self.fig_cm.clear()
        ax  = self.fig_cm.add_subplot(111)
        cm  = self.results["cm"]

        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                    cmap="Blues", cbar=False,
                    xticklabels=["Prédit : Non", "Prédit : Oui"],
                    yticklabels=["Réel : Non",   "Réel : Oui"],
                    linewidths=1, linecolor="#45475a",
                    annot_kws={"size": 13, "weight": "bold"})
        ax.set_title("Matrice de confusion (jeu de test)", fontsize=9, pad=6)
        ax.tick_params(axis="both", labelsize=8)

        if proba is not None:
            predicted_class = "Oui" if proba >= 0.5 else "Non"
            ax.set_xlabel(f"Prédiction actuelle : {predicted_class} ({proba*100:.1f}%)",
                          fontsize=8, color=YELL)
        self.fig_cm.tight_layout()
        self.cv_cm.draw()
   
    # Tableau métriques
    def _draw_perf_table(self):
        self.fig_perf.clear()
        ax = self.fig_perf.add_subplot(111)
        ax.axis("off")

        r = self.results
        rows = [
            ["Accuracy",  f"{r['accuracy']*100:.1f}%"],
            ["F1-Score",  f"{r['f1']*100:.1f}%"],
            ["AUC-ROC",   f"{r['auc']*100:.1f}%"],
        ]
        tbl = ax.table(cellText=rows,
                       colLabels=["Métrique", "Valeur"],
                       cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 2.2)

        for (row, col), cell in tbl.get_celld().items():
            cell.set_facecolor(BTN_BG)
            cell.set_edgecolor("#45475a")
            if row == 0:
                cell.set_facecolor("#313244")
                cell.set_text_props(color=ACCENT, fontweight="bold")
            else:
                cell.set_text_props(color=GREEN_OK)

        ax.set_title("Random Forest\n(jeu de test 20%)",
                     fontsize=8, color=FG_TEXT, pad=6)
        self.fig_perf.tight_layout()
        self.cv_perf.draw()
# 7.  POINT D'ENTREE
if __name__ == "__main__":
    print("⏳  Chargement et préparation du dataset...")
    X, y, features = load_and_prepare(DATASET_PATH)
    print(f"✅  {len(X):,} patients | {len(features)} features")
    print(f"   Taux HA (cible clinique) : {y.mean()*100:.1f}%")
    print("\n Modèle : Random Forest (n_estimators=150, max_depth=12)")
    model, scaler, results, importances, feat_names = train_model(X, y)
    print("🚀  Lancement de la simulation...\n")
    app = SimApp(model, scaler, results, importances, feat_names)
    app.mainloop()
