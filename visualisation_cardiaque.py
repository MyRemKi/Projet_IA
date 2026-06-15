import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

DATASET_PATH = "heart_attack_china.csv"

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).replace("nan", float("nan"))
    df.drop(columns=["Patient_ID", "Province"], inplace=True, errors="ignore")
    mode_edu = df.groupby("Region")["Education_Level"].transform(
        lambda x: x.mode()[0] if not x.mode().empty else "Secondary"
    )
    df["Education_Level"] = df["Education_Level"].fillna(mode_edu)
    bins   = [0, 29, 39, 49, 59, 69, 79, 120]
    labels = ["<30", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
    df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)
    def bp_cat(v):
        if v < 120:  return "Normale (<120)"
        if v < 130:  return "Elevée (120-129)"
        if v < 140:  return "HTA St.1 (130-139)"
        return "HTA St.2 (>=140)"
    df["BP_Category"] = df["Blood_Pressure"].apply(bp_cat)
    def clinical_score(row):
        s = 0
        if row["Age"] >= 65:   s += 3
        elif row["Age"] >= 55: s += 2
        elif row["Age"] >= 45: s += 1
        if row["Hypertension"]         == "Yes": s += 3
        if row["Diabetes"]             == "Yes": s += 2
        if row["Smoking_Status"]       == "Smoker": s += 2
        if row["Obesity"]              == "Yes": s += 1
        if row["Family_History_CVD"]   == "Yes": s += 2
        if row["Previous_Heart_Attack"] == "Yes": s += 4
        if row["Chronic_Kidney_Disease"] == "Yes": s += 2
        if row["Cholesterol_Level"]    == "High": s += 2
        if row["Physical_Activity"]    == "Low":  s += 1
        if row["Stress_Level"]         == "High": s += 1
        if row["Blood_Pressure"] >= 140: s += 2
        elif row["Blood_Pressure"] >= 130: s += 1
        return s
    df["Clinical_Score"] = df.apply(clinical_score, axis=1)
    df["HA_Binary"]      = (df["Heart_Attack"] == "Yes").astype(int)
    return df

PALETTE= {"No": "#4e91d9", "Yes": "#e05c5c"}
BG_APP = "#1e1e2e"
BG_FRAME = "#2a2a3e"
FG_TEXT= "#cdd6f4"
ACCENT  = "#89b4fa"
BTN_BG = "#313244"

plt.rcParams.update({
    "figure.facecolor": "#1e1e2e",
    "axes.facecolor":   "#2a2a3e",
    "axes.edgecolor":   "#585b70",
    "axes.labelcolor":  "#cdd6f4",
    "xtick.color": "#cdd6f4",
    "ytick.color": "#cdd6f4",
    "text.color": "#cdd6f4",
    "grid.color":  "#45475a",
    "grid.alpha": 0.4,
})

GRAPH_TYPES = [ "Distribution âge (Histogramme)",  "Répartition Heart Attack (Pie)",  "Boxplot Âge par Heart Attack",  "Heatmap Corrélations",
    "Scatter :Âge vs Pression (coloré risque)",
    "Barplot :Taux HA par Région","Barplot : Taux HA par Tranche d'âge", "Barplot : Taux HA par Sexe",
    "Barplot :Taux HA par Cholestérol",
    "Barplot : Taux HA par Activité Physique","Barplot : Taux HA par Niveau de Stress","Barplot : Taux HA par Hypertension","Barplot : Taux HA par Tabagisme","Barplot : Taux HA par Diabète",
    "Barplot: Taux HA par Revenu","Barplot : Taux HA par Education",
    "Barplot: Usage MTC vs Risque HA","Countplot : Effectifs par Région",
    "Violin : Score Clinique par Tranche d'âge","KDE : Distribution Pression Artérielle",
    "Boxplot : Score CVD par Région","Scatter : Score Clinique vs Âge",]

FILTER_COLS = {
    "Sexe":     "Gender",
"Région":   "Region",
"Tabagisme":"Smoking_Status",
"Hypertension": "Hypertension",
"Diabète":  "Diabetes",
"Activité": "Physical_Activity",
"Stress":   "Stress_Level",
"Cholestérol":  "Cholesterol_Level",
"Revenu":    "Income_Level",
  "Rural/Urbain": "Rural_or_Urban",
    "Heart Attack": "Heart_Attack",
    }

# app tkinter de visualisaton avec filtres dynamique
class VisuApp(tk.Tk):
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self.df_full = df
        self.title("❤  Heart Attack Risk China — Visualisation")
        self.configure(bg=BG_APP)
        self.state("zoomed")
        self._build_filter_panel()
        self._build_graph_panel()
        self._build_canvas_panel()
        self.render_graph()

    def _build_filter_panel(self):
        frm = tk.Frame(self, bg=BG_FRAME, width=240)
        frm.pack(side="left", fill="y", padx=(8, 4), pady=8)
        frm.pack_propagate(False)
        tk.Label(frm, text="🔍  FILTRES", bg=BG_FRAME, fg=ACCENT,
                 font=("Segoe UI", 13, "bold")).pack(pady=(14, 6))
        self.filter_vars = {}
        for label, col in FILTER_COLS.items():
            vals = ["Tous"] + sorted(self.df_full[col].dropna().unique().tolist())
            tk.Label(frm, text=label, bg=BG_FRAME, fg=FG_TEXT,
                     font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(6, 1))
            var = tk.StringVar(value="Tous")
            ttk.Combobox(frm, textvariable=var, values=vals,
                         state="readonly", width=20).pack(padx=12, pady=(0, 2))
            self.filter_vars[col] = var
        tk.Label(frm, text="Âge min", bg=BG_FRAME, fg=FG_TEXT,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(8, 1))
        self.age_min = tk.IntVar(value=int(self.df_full["Age"].min()))
        tk.Spinbox(frm, from_=int(self.df_full["Age"].min()),
                   to=int(self.df_full["Age"].max()),
                   textvariable=self.age_min,
                   width=8, bg=BTN_BG, fg=FG_TEXT).pack(padx=12, anchor="w")
        tk.Label(frm, text="Âge max", bg=BG_FRAME, fg=FG_TEXT,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(4, 1))
        self.age_max = tk.IntVar(value=int(self.df_full["Age"].max()))
        tk.Spinbox(frm, from_=int(self.df_full["Age"].min()),
                   to=int(self.df_full["Age"].max()),
                   textvariable=self.age_max,
                   width=8, bg=BTN_BG, fg=FG_TEXT).pack(padx=12, anchor="w")
        tk.Button(frm, text="▶  Appliquer", command=self.render_graph,
                  bg=ACCENT, fg="#1e1e2e", font=("Segoe UI", 10, "bold"),
                  relief="flat", cursor="hand2", pady=6).pack(
                      fill="x", padx=12, pady=(14, 4))
        tk.Button(frm, text="↺  Réinitialiser", command=self.reset_filters,
                  bg=BTN_BG, fg=FG_TEXT, font=("Segoe UI", 9),
                  relief="flat", cursor="hand2", pady=4).pack(fill="x", padx=12)
        self.lbl_count = tk.Label(frm, text="", bg=BG_FRAME, fg="#a6e3a1",
                                  font=("Segoe UI", 8))
        self.lbl_count.pack(pady=10)

    def _build_graph_panel(self):
        frm = tk.Frame(self, bg=BG_FRAME, width=270)
        frm.pack(side="left", fill="y", padx=4, pady=8)
        frm.pack_propagate(False)
        tk.Label(frm, text="📊  TYPE DE GRAPHIQUE", bg=BG_FRAME, fg=ACCENT,
                 font=("Segoe UI", 11, "bold")).pack(pady=(14, 6))
        lb_frame = tk.Frame(frm, bg=BG_FRAME)
        lb_frame.pack(fill="both", expand=True, padx=8)
        scrollbar = tk.Scrollbar(lb_frame)
        scrollbar.pack(side="right", fill="y")
        self.listbox = tk.Listbox(
            lb_frame, yscrollcommand=scrollbar.set,
            bg=BTN_BG, fg=FG_TEXT, selectbackground=ACCENT,
            selectforeground="#1e1e2e", font=("Segoe UI", 9),
            relief="flat", bd=0, activestyle="none"
        )
        for g in GRAPH_TYPES:
            self.listbox.insert(tk.END, g)
        self.listbox.select_set(0)
        self.listbox.pack(fill="both", expand=True)
        scrollbar.config(command=self.listbox.yview)
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.render_graph())

    def _build_canvas_panel(self):
        self.canvas_frame = tk.Frame(self, bg=BG_APP)
        self.canvas_frame.pack(side="right", fill="both", expand=True,
                               padx=(4, 8), pady=8)
        self.fig = plt.Figure(figsize=(10, 6), tight_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, self.canvas_frame)
        toolbar.config(bg=BG_FRAME)
        toolbar.update()

    def get_filtered_df(self):
        df = self.df_full.copy()
        df = df[(df["Age"] >= self.age_min.get()) & (df["Age"] <= self.age_max.get())]
        for col, var in self.filter_vars.items():
            v = var.get()
            if v != "Tous":
                df = df[df[col] == v]
        self.lbl_count.config(text=f"{len(df):,} patients sélectionnés")
        return df

    def reset_filters(self):
        for var in self.filter_vars.values():
            var.set("Tous")
        self.age_min.set(int(self.df_full["Age"].min()))
        self.age_max.set(int(self.df_full["Age"].max()))
        self.render_graph()

    def render_graph(self):
        df = self.get_filtered_df()
        if len(df) == 0:
            messagebox.showwarning("Filtres", "Aucune donnée avec ces filtres.")
            return
        sel = self.listbox.curselection()
        g = GRAPH_TYPES[sel[0]] if sel else GRAPH_TYPES[0]
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        try:
            self._draw(ax, df, g)
        except Exception as exc:
            ax.text(0.5, 0.5, f"Erreur : {exc}", ha="center", va="center",
                    transform=ax.transAxes, color="tomato", fontsize=10)
        self.canvas.draw()

    def _draw(self, ax, df, g):
        if g == "Distribution âge (Histogramme)":
            for ha, grp in df.groupby("Heart_Attack"):
                ax.hist(grp["Age"], bins=20, alpha=0.7, label=f"HA={ha}",
                        color=PALETTE.get(ha, "#aaa"), edgecolor="none")
            ax.set(title="Distribution de l'âge par statut Heart Attack",
                   xlabel="Âge", ylabel="Effectif")
            ax.legend()

        elif g == "Répartition Heart Attack (Pie)":
            counts = df["Heart_Attack"].value_counts()
            colors = [PALETTE.get(k, "#aaa") for k in counts.index]
            ax.pie(counts, labels=counts.index, autopct="%1.1f%%",
                   colors=colors, startangle=90,
                   wedgeprops=dict(edgecolor="#1e1e2e", linewidth=2))
            ax.set_title(f"Répartition Heart Attack — {len(df):,} patients")

        elif g == "Boxplot Âge par Heart Attack":
            data = [df[df["Heart_Attack"] == v]["Age"].values for v in ["No", "Yes"]]
            bp = ax.boxplot(data, labels=["Non", "Oui"], patch_artist=True,
                            medianprops=dict(color="#f38ba8", lw=2))
            for patch, col in zip(bp["boxes"], [PALETTE["No"], PALETTE["Yes"]]):
                patch.set_facecolor(col)
            ax.set(title="Distribution de l'âge selon le statut Heart Attack",
                   xlabel="Heart Attack", ylabel="Âge")

        elif g == "Heatmap Corrélations":
            from sklearn.preprocessing import LabelEncoder
            dfc = df.select_dtypes(include=["number"]).copy()
            for c in df.select_dtypes("object").columns:
                try:
                    dfc[c] = LabelEncoder().fit_transform(df[c].astype(str))
                except Exception:
                    pass
            dfc.drop(columns=["HA_Binary"], errors="ignore", inplace=True)
            corr = dfc.corr()
            sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0,
                        linewidths=0.3, annot=False, cbar_kws={"shrink": 0.7})
            ax.set_title("Heatmap de corrélation — variables numériques + encodées")
            ax.tick_params(axis="x", rotation=45)

        elif g == "Scatter : Âge vs Pression (coloré risque)":
            sample = df.sample(min(5000, len(df)), random_state=42)
            for ha, grp in sample.groupby("Heart_Attack"):
                ax.scatter(grp["Age"], grp["Blood_Pressure"],
                           alpha=0.35, s=12, label=f"HA={ha}",
                           color=PALETTE.get(ha, "#aaa"))
            ax.set(title="Âge vs Pression artérielle (couleur = risque)",
                   xlabel="Âge", ylabel="Pression artérielle (mmHg)")
            ax.legend()

        elif g == "Scatter : Score Clinique vs Âge":
            sample = df.sample(min(4000, len(df)), random_state=42)
            sc = ax.scatter(sample["Age"], sample["Clinical_Score"],
                            c=sample["HA_Binary"], cmap="RdBu_r",
                            alpha=0.5, s=15)
            plt.colorbar(sc, ax=ax, label="Heart Attack (1=Oui)")
            ax.set(title="Score clinique vs Âge",
                   xlabel="Âge", ylabel="Score de risque clinique")

        elif g == "Violin : Score Clinique par Tranche d'âge":
            order_all = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
            df2 = df.copy()
            df2["Age_Group"] = df2["Age_Group"].astype(str)
            order_ex = [o for o in order_all if o in df2["Age_Group"].unique()]
            if len(order_ex) == 0:
                ax.text(0.5, 0.5, "Pas assez de données", ha="center",
                        va="center", transform=ax.transAxes)
                return
            sns.violinplot(data=df2, x="Age_Group", y="Clinical_Score",
                           hue="Heart_Attack", order=order_ex,
                           palette=PALETTE, ax=ax, inner="quartile",
                           legend=True)
            ax.set(title="Score clinique par tranche d'âge",
                   xlabel="Tranche d'âge", ylabel="Score clinique")
            ax.tick_params(axis="x", rotation=20)

        elif g == "KDE : Distribution Pression Artérielle":
            for ha, grp in df.groupby("Heart_Attack"):
                grp["Blood_Pressure"].plot.kde(ax=ax, label=f"HA={ha}",
                                               color=PALETTE.get(ha, "#aaa"), lw=2)
            ax.set(title="Distribution de la pression artérielle",
                   xlabel="Pression artérielle (mmHg)", ylabel="Densité")
            ax.legend()

        elif g == "Boxplot : Score CVD par Région":
            regions = sorted(df["Region"].dropna().unique())
            if len(regions) == 0:
                ax.text(0.5, 0.5, "Pas de données", ha="center",
                        va="center", transform=ax.transAxes)
                return
            data_r = [df[df["Region"] == r]["CVD_Risk_Score"].values for r in regions]
            bp2 = ax.boxplot(data_r, labels=regions, patch_artist=True,
                             medianprops=dict(color="#f38ba8", lw=2))
            colors = ["#89b4fa","#a6e3a1","#f9e2af","#cba6f7","#fab387"]
            for patch, c in zip(bp2["boxes"], colors):
                patch.set_facecolor(c)
            ax.set(title="Score CVD par Région", xlabel="Région",
                   ylabel="CVD Risk Score")

        elif g == "Countplot : Effectifs par Région":
            regions = sorted(df["Region"].dropna().unique())
            for ha, grp in df.groupby("Heart_Attack"):
                counts = grp["Region"].value_counts().reindex(regions, fill_value=0)
                ax.bar(counts.index, counts.values, alpha=0.7,
                       label=f"HA={ha}", color=PALETTE.get(ha, "#aaa"))
            ax.set(title="Effectifs par Région et statut Heart Attack",
                   xlabel="Région", ylabel="Effectif")
            ax.tick_params(axis="x", rotation=20)
            ax.legend()

        else:
            bar_map = {
                "Barplot : Taux HA par Région":     "Region",
                "Barplot : Taux HA par Tranche d'âge":  "Age_Group",
                "Barplot : Taux HA par Sexe":      "Gender",
                "Barplot : Taux HA par Cholestérol":  "Cholesterol_Level",
                "Barplot : Taux HA par Activité Physique": "Physical_Activity",
                "Barplot : Taux HA par Niveau de Stress": "Stress_Level",
                "Barplot : Taux HA par Hypertension":    "Hypertension",
                "Barplot : Taux HA par Tabagisme":      "Smoking_Status",
                "Barplot : Taux HA par Diabète":           "Diabetes",
                "Barplot : Taux HA par Revenu": "Income_Level",
                "Barplot : Taux HA par Education":"Education_Level",
                "Barplot : Usage MTC vs Risque HA":"TCM_Use",
            }
            if g in bar_map:
                col  = bar_map[g]
                df2  = df.copy()
                df2[col] = df2[col].astype(str)
                taux = (df2.groupby(col)["HA_Binary"].mean() * 100).sort_values(ascending=False)
                if taux.empty:
                    ax.text(0.5, 0.5, "Pas assez de données", ha="center",
                            va="center", transform=ax.transAxes)
                    return
                bars = ax.bar(taux.index, taux.values,
                              color=ACCENT, edgecolor="none", alpha=0.85)
                for bar, val in zip(bars, taux.values):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.2, f"{val:.1f}%",
                            ha="center", va="bottom", fontsize=9, color=FG_TEXT)
                mean_all = df2["HA_Binary"].mean() * 100
                ax.axhline(mean_all, color="#f38ba8", lw=1.5, ls="--",
                           label=f"Moyenne globale {mean_all:.1f}%")
                ax.set(title=f"Taux de Heart Attack par {col}",
                       xlabel=col, ylabel="Taux HA (%)")
                ax.set_ylim(0, taux.max() * 1.3)
                ax.tick_params(axis="x", rotation=30)
                ax.legend(fontsize=8)


if __name__ == "__main__":
    print("⏳  Chargement du dataset...")
    df = load_and_clean(DATASET_PATH)
    print(f"✅  {len(df):,} patients | {df.shape[1]} colonnes")
    print(f"   Régions : {sorted(df['Region'].unique().tolist())}")
    app = VisuApp(df)
    app.mainloop()
