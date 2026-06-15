import sys, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Wedge, Circle
import seaborn as sns

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QStackedWidget, QPushButton, QLabel, QFileDialog, QComboBox,
    QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget, QListWidgetItem,
    QTableWidget, QTableWidgetItem, QHeaderView, QSplitter,
    QGroupBox, QFormLayout, QScrollArea, QTextEdit, QProgressBar,
    QSlider, QFrame, QTabWidget, QMessageBox, QSizePolicy,
    QGridLayout, QCheckBox, QAbstractItemView, QToolButton,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer
from PyQt5.QtGui import QFont, QColor, QPalette, QIcon, QPixmap, QBrush

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

C = {
    "base":    "#1e1e2e", "mantle":   "#181825", "crust":    "#11111b",
    "surface0":"#313244", "surface1": "#45475a", "surface2": "#585b70",
    "overlay0":"#6c7086", "text":     "#cdd6f4", "subtext":  "#a6adc8",
    "blue":    "#89b4fa", "lavender": "#b4befe", "mauve":    "#cba6f7",
    "red":     "#f38ba8", "maroon":   "#eba0ac", "peach":    "#fab387",
    "yellow":  "#f9e2af", "green":    "#a6e3a1", "teal":     "#94e2d5",
    "sky":     "#89dceb",
}
PALETTE = {"No": C["blue"], "Yes": C["red"]}

STYLESHEET = f"""
* {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 13px; }}
QMainWindow, QWidget {{ background-color: {C["base"]}; color: {C["text"]}; }}
QWidget#sidebar {{ background-color: {C["mantle"]}; border-right: 1px solid {C["surface1"]}; }}
QWidget#card {{ background-color: {C["surface0"]}; border-radius: 10px; border: 1px solid {C["surface1"]}; padding: 8px; }}
QPushButton {{
    background-color: {C["surface0"]}; color: {C["text"]};
    border: 1px solid {C["surface1"]}; border-radius: 6px; padding: 7px 16px;
}}
QPushButton:hover {{ background-color: {C["surface1"]}; border-color: {C["blue"]}; color: {C["blue"]}; }}
QPushButton:pressed {{ background-color: {C["blue"]}; color: {C["base"]}; }}
QPushButton#accent {{
    background-color: {C["blue"]}; color: {C["base"]};
    font-weight: bold; border: none; border-radius: 6px; padding: 8px 18px;
}}
QPushButton#accent:hover {{ background-color: {C["lavender"]}; }}
QPushButton#danger {{ background-color: {C["red"]}; color: {C["base"]}; font-weight: bold; border: none; border-radius: 6px; }}
QPushButton#danger:hover {{ background-color: {C["maroon"]}; }}
QPushButton#success {{ background-color: {C["green"]}; color: {C["base"]}; font-weight: bold; border: none; border-radius: 6px; }}
QPushButton#success:hover {{ background-color: {C["teal"]}; }}
QPushButton#nav {{
    background-color: transparent; color: {C["subtext"]};
    border: none; border-radius: 8px;
    padding: 12px 8px; text-align: left; font-size: 12px;
}}
QPushButton#nav:hover {{ background-color: {C["surface0"]}; color: {C["text"]}; }}
QPushButton#nav_active {{
    background-color: {C["surface1"]}; color: {C["blue"]};
    border: none; border-left: 3px solid {C["blue"]};
    border-radius: 0px 8px 8px 0px;
    padding: 12px 8px; text-align: left; font-size: 12px; font-weight: bold;
}}
QComboBox {{
    background-color: {C["surface0"]}; color: {C["text"]};
    border: 1px solid {C["surface1"]}; border-radius: 5px; padding: 5px 10px;
}}
QComboBox:hover {{ border-color: {C["blue"]}; }}
QComboBox QAbstractItemView {{
    background-color: {C["mantle"]}; color: {C["text"]};
    selection-background-color: {C["surface1"]}; border: 1px solid {C["surface1"]};
}}
QComboBox::drop-down {{ border: none; }}
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {C["surface0"]}; color: {C["text"]};
    border: 1px solid {C["surface1"]}; border-radius: 5px; padding: 5px 10px;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {C["blue"]}; }}
QTableWidget {{
    background-color: {C["mantle"]}; color: {C["text"]};
    border: 1px solid {C["surface1"]}; gridline-color: {C["surface0"]};
    alternate-background-color: {C["crust"]};
    selection-background-color: {C["surface1"]};
}}
QTableWidget::item {{ padding: 4px 8px; }}
QTableWidget::item:selected {{ background-color: {C["surface1"]}; color: {C["blue"]}; }}
QHeaderView::section {{
    background-color: {C["surface0"]}; color: {C["blue"]};
    border: none; border-right: 1px solid {C["surface1"]};
    border-bottom: 2px solid {C["blue"]}; padding: 7px 10px; font-weight: bold;
}}
QHeaderView::section:hover {{ background-color: {C["surface1"]}; cursor: pointer; }}
QScrollBar:vertical {{ background-color: {C["mantle"]}; width: 8px; border-radius: 4px; }}
QScrollBar::handle:vertical {{ background-color: {C["surface2"]}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background-color: {C["blue"]}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background-color: {C["mantle"]}; height: 8px; border-radius: 4px; }}
QScrollBar::handle:horizontal {{ background-color: {C["surface2"]}; border-radius: 4px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background-color: {C["blue"]}; }}
QListWidget {{
    background-color: {C["mantle"]}; color: {C["text"]};
    border: 1px solid {C["surface1"]}; border-radius: 6px; outline: none;
}}
QListWidget::item {{ padding: 6px 10px; border-radius: 4px; }}
QListWidget::item:hover {{ background-color: {C["surface0"]}; }}
QListWidget::item:selected {{ background-color: {C["surface1"]}; color: {C["blue"]}; font-weight: bold; }}
QTabWidget::pane {{ border: 1px solid {C["surface1"]}; border-radius: 8px; background-color: {C["base"]}; }}
QTabBar::tab {{
    background-color: {C["surface0"]}; color: {C["subtext"]};
    border: 1px solid {C["surface1"]}; padding: 8px 18px;
    margin-right: 2px; border-top-left-radius: 7px; border-top-right-radius: 7px;
}}
QTabBar::tab:selected {{ background-color: {C["blue"]}; color: {C["base"]}; font-weight: bold; }}
QTabBar::tab:hover:!selected {{ background-color: {C["surface1"]}; color: {C["text"]}; }}
QGroupBox {{
    color: {C["blue"]}; border: 1px solid {C["surface1"]}; border-radius: 8px;
    margin-top: 14px; font-weight: bold; padding: 8px 4px;
}}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding: 0 8px; background-color: {C["base"]}; }}
QProgressBar {{
    background-color: {C["surface0"]}; border: 1px solid {C["surface1"]};
    border-radius: 5px; text-align: center; color: {C["text"]}; height: 14px;
}}
QProgressBar::chunk {{ background-color: {C["blue"]}; border-radius: 5px; }}
QSlider::groove:horizontal {{ background-color: {C["surface1"]}; height: 5px; border-radius: 3px; }}
QSlider::handle:horizontal {{
    background-color: {C["blue"]}; width: 15px; height: 15px;
    margin: -5px 0; border-radius: 7px;
}}
QSlider::sub-page:horizontal {{ background-color: {C["blue"]}; border-radius: 3px; }}
QTextEdit {{
    background-color: {C["mantle"]}; color: {C["text"]};
    border: 1px solid {C["surface1"]}; border-radius: 6px; padding: 6px;
}}
QSplitter::handle {{ background-color: {C["surface1"]}; }}
QFrame#separator {{ background-color: {C["surface1"]}; }}
QCheckBox {{ color: {C["text"]}; spacing: 6px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border: 2px solid {C["surface2"]}; border-radius: 3px;
    background-color: {C["surface0"]};
}}
QCheckBox::indicator:checked {{ background-color: {C["blue"]}; border-color: {C["blue"]}; }}
"""

plt.rcParams.update({
    "figure.facecolor": C["base"],    "axes.facecolor":  C["mantle"],
    "axes.edgecolor":   C["surface2"],"axes.labelcolor": C["text"],
    "xtick.color":      C["subtext"], "ytick.color":     C["subtext"],
    "text.color":       C["text"],    "grid.color":      C["surface1"],
    "grid.alpha":       0.35,         "legend.facecolor":C["surface0"],
    "legend.edgecolor": C["surface1"],"font.family":     "DejaVu Sans",
})

# donnees partagées entre toutes les pages (singleton)
class AppData:
    df_raw:     pd.DataFrame = None
    df_working: pd.DataFrame = None
    file_path:  str = ""
    model_rf    = None
    model_lr    = None
    scaler      = None
    results_rf  = None
    results_lr  = None
    importances = None
    features    = None
    callbacks: list = []

    @classmethod
    def on_data_changed(cls, fn):
        cls.callbacks.append(fn)

    @classmethod
    def notify(cls):
        for fn in cls.callbacks:
            try: fn()
            except: pass

AD = AppData()

ORDINAL_MAPS = {
    "Cholesterol_Level":      {"Low":0,"Normal":1,"High":2},
    "Physical_Activity":      {"Low":0,"Medium":1,"High":2},
    "Stress_Level":           {"Low":0,"Medium":1,"High":2},
    "Income_Level":           {"Low":0,"Middle":1,"High":2},
    "Education_Level":        {"Primary":0,"Secondary":1,"Higher":2},
    "Air_Pollution_Exposure": {"Low":0,"Medium":1,"High":2},
    "Diet_Score":             {"Poor":0,"Moderate":1,"Healthy":2},
    "Healthcare_Access":      {"Poor":0,"Moderate":1,"Good":2},
    "Hospital_Availability":  {"Low":0,"Medium":1,"High":2},
    "Alcohol_Consumption":    {"No":0,"Yes":1},
}
BINARY_YES_NO = ["Hypertension","Diabetes","Obesity","Family_History_CVD",
                  "Chronic_Kidney_Disease","Previous_Heart_Attack","TCM_Use"]
NOMINAL_COLS  = ["Gender","Smoking_Status","Rural_or_Urban","Region","Employment_Status"]
OH_RULES = {
    "Gender":           {"drop":"Female",    "cols":{"Male":"Gender_Male"}},
    "Smoking_Status":   {"drop":"Non-Smoker","cols":{"Smoker":"Smoking_Status_Smoker"}},
    "Rural_or_Urban":   {"drop":"Rural",     "cols":{"Urban":"Rural_or_Urban_Urban"}},
    "Region":           {"drop":"Central",   "cols":{"Eastern":"Region_Eastern","Northern":"Region_Northern",
                                                      "Southern":"Region_Southern","Western":"Region_Western"}},
    "Employment_Status":{"drop":"Employed",  "cols":{"Retired":"Employment_Status_Retired",
                                                      "Unemployed":"Employment_Status_Unemployed"}},
}

def compute_clinical_score(row):
    s = 0
    age = int(row.get("Age", 50))
    if age >= 65: s += 3
    elif age >= 55: s += 2
    elif age >= 45: s += 1
    def yn(k): return str(row.get(k,"No")) in ("Yes","1","True")
    if yn("Hypertension"):          s += 3
    if yn("Diabetes"):              s += 2
    if str(row.get("Smoking_Status","Non-Smoker")) == "Smoker": s += 2
    if yn("Obesity"):               s += 1
    if yn("Family_History_CVD"):    s += 2
    if yn("Previous_Heart_Attack"): s += 4
    if yn("Chronic_Kidney_Disease"):s += 2
    if str(row.get("Cholesterol_Level","Normal")) == "High": s += 2
    if str(row.get("Physical_Activity","Medium")) == "Low":  s += 1
    if str(row.get("Stress_Level","Low"))         == "High": s += 1
    bp = float(row.get("Blood_Pressure", 120))
    if bp >= 140: s += 2
    elif bp >= 130: s += 1
    return s

def enrich_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["object","string"]).columns:
        df[col] = df[col].astype(str).replace("nan", float("nan"))
    bins   = [0,29,39,49,59,69,79,120]
    labels = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
    df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)
    def bp_cat(v):
        if v < 120: return "Normale (<120)"
        if v < 130: return "Elevée (120-129)"
        if v < 140: return "HTA St.1 (130-139)"
        return "HTA St.2 (>=140)"
    df["BP_Category"] = df["Blood_Pressure"].apply(bp_cat)
    df["Clinical_Score"] = df.apply(compute_clinical_score, axis=1)
    df["HA_Binary"] = (df["Heart_Attack"] == "Yes").astype(int)
    return df

def prepare_for_ml(df: pd.DataFrame):
    dfc = df.copy()
    dfc.drop(columns=["Patient_ID","Province"], inplace=True, errors="ignore")
    for col in dfc.select_dtypes(include=["object","string"]).columns:
        dfc[col] = dfc[col].astype(str).replace("nan", float("nan"))
    if "Region" in dfc.columns:
        mode_edu = dfc.groupby("Region")["Education_Level"].transform(
            lambda x: x.mode()[0] if not x.mode().empty else "Secondary")
        dfc["Education_Level"] = dfc["Education_Level"].fillna(mode_edu)
    dfc["_clinical"] = dfc.apply(compute_clinical_score, axis=1)
    threshold = dfc["_clinical"].quantile(0.84)
    dfc["HA_Clinical"] = (dfc["_clinical"] >= threshold).astype(int)
    for col, mapping in ORDINAL_MAPS.items():
        if col in dfc.columns:
            dfc[col] = dfc[col].map(mapping)
    for col in BINARY_YES_NO:
        if col in dfc.columns:
            dfc[col] = (dfc[col] == "Yes").astype(int)
    dfc = pd.get_dummies(dfc, columns=[c for c in NOMINAL_COLS if c in dfc.columns], drop_first=True)
    dfc.drop(columns=["Heart_Attack","_clinical","Age_Group","BP_Category","Clinical_Score",
                       "HA_Binary"], inplace=True, errors="ignore")
    dfc = dfc.fillna(dfc.median(numeric_only=True))
    features = [c for c in dfc.columns if c != "HA_Clinical"]
    return dfc[features], dfc["HA_Clinical"], features

# canvas matplotlib encapsulé pr PyQt5
class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, w=8, h=5, dpi=96):
        self.fig = Figure(figsize=(w, h), dpi=dpi, facecolor=C["base"])
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(200, 150)

# thread entrnmt RF et reg log en arriere plan
class TrainThread(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, df, sample_size=8000):
        super().__init__()
        self.df, self.sample_size = df, sample_size

    def run(self):
        try:
            self.progress.emit("Préparation des données...")
            X, y, features = prepare_for_ml(self.df)
            idx = np.random.choice(len(X), min(self.sample_size, len(X)), replace=False)
            Xs, ys = X.iloc[idx], y.iloc[idx]
            X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.2, random_state=42, stratify=ys)
            scaler  = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_te_s  = scaler.transform(X_te)

            self.progress.emit("Entraînement Random Forest (150 arbres)...")
            rf = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                        class_weight="balanced", random_state=42, n_jobs=-1)
            rf.fit(X_tr_s, y_tr)
            proba_rf = rf.predict_proba(X_te_s)[:,1]
            imp = pd.Series(rf.feature_importances_, index=X_tr.columns).sort_values(ascending=False)

            self.progress.emit("Entraînement Régression Logistique...")
            lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
            lr.fit(X_tr_s, y_tr)
            proba_lr = lr.predict_proba(X_te_s)[:,1]

            self.finished.emit({
                "rf": rf, "lr": lr, "scaler": scaler, "features": list(X_tr.columns),
                "results_rf": {
                    "accuracy": accuracy_score(y_te, rf.predict(X_te_s)),
                    "f1":       f1_score(y_te, rf.predict(X_te_s)),
                    "auc":      roc_auc_score(y_te, proba_rf),
                    "cm":       confusion_matrix(y_te, rf.predict(X_te_s)),
                },
                "results_lr": {
                    "accuracy": accuracy_score(y_te, lr.predict(X_te_s)),
                    "f1":       f1_score(y_te, lr.predict(X_te_s)),
                    "auc":      roc_auc_score(y_te, proba_lr),
                    "cm":       confusion_matrix(y_te, lr.predict(X_te_s)),
                },
                "importances": imp,
            })
        except Exception as e:
            self.error.emit(str(e))

def sep(orientation="h"):
    f = QFrame()
    f.setObjectName("separator")
    f.setFrameShape(QFrame.HLine if orientation == "h" else QFrame.VLine)
    f.setFixedHeight(1) if orientation == "h" else f.setFixedWidth(1)
    f.setStyleSheet(f"background-color: {C['surface1']};")
    return f

def label_title(text):
    l = QLabel(text)
    l.setStyleSheet(f"color: {C['blue']}; font-size: 20px; font-weight: bold;")
    return l

def label_sub(text):
    l = QLabel(text)
    l.setStyleSheet(f"color: {C['subtext']}; font-size: 11px;")
    return l

def stat_card(title, value, color=None):
    color = color or C["blue"]
    w = QWidget(); w.setObjectName("card")
    w.setStyleSheet(f"background-color: {C['surface0']}; border-radius: 10px; border: 1px solid {C['surface1']};")
    lay = QVBoxLayout(w); lay.setContentsMargins(14,12,14,12); lay.setSpacing(4)
    v = QLabel(value); v.setStyleSheet(f"color:{color}; font-size:24px; font-weight:bold;")
    v.setAlignment(Qt.AlignCenter)
    t = QLabel(title); t.setStyleSheet(f"color:{C['subtext']}; font-size:11px;")
    t.setAlignment(Qt.AlignCenter)
    lay.addWidget(v); lay.addWidget(t)
    return w, v

def btn(text, obj_name="", parent=None):
    b = QPushButton(text, parent)
    if obj_name: b.setObjectName(obj_name)
    b.setCursor(Qt.PointingHandCursor)
    return b

# thread chargmt csv en bg - evite le gel de l'UI
class LoadThread(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(object, str)
    error    = pyqtSignal(str)

    def __init__(self, path):
        super().__init__(); self.path = path

    def run(self):
        try:
            self.progress.emit("Lecture du fichier…")
            df = pd.read_csv(self.path)
            self.progress.emit(f"Traitement de {len(df):,} lignes…")
            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].astype(str).replace("nan", float("nan"))
            self.finished.emit(df, self.path)
        except Exception as e:
            self.error.emit(str(e))


# zone drag&drop pour deposer un fichier csv
class DropZone(QWidget):
    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._hover = False
        self._ok    = False
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter); lay.setContentsMargins(40, 30, 40, 30); lay.setSpacing(8)
        self.icon_lbl = QLabel("📂")
        self.icon_lbl.setStyleSheet("font-size:48px; background:transparent;")
        self.icon_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.icon_lbl)
        self.lbl_hint = QLabel("Glissez un fichier CSV ici")
        self.lbl_hint.setStyleSheet(f"color:{C['subtext']};font-size:12px;background:transparent;")
        self.lbl_hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.lbl_hint)
        self.lbl_file = QLabel("Aucun fichier sélectionné")
        self.lbl_file.setStyleSheet(f"color:{C['subtext']};font-size:13px;background:transparent;")
        self.lbl_file.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.lbl_file)
        lay.addSpacing(8)
        self.btn_open = btn("  Parcourir…  ", "accent")
        self.btn_open.setFixedWidth(200)
        lay.addWidget(self.btn_open, alignment=Qt.AlignCenter)
        self._refresh_style()

    def _refresh_style(self):
        if self._ok:
            self.setStyleSheet(
                f"DropZone{{background:{C['surface0']};border:2px solid {C['green']};"
                f"border-radius:14px;}}"
            )
        elif self._hover:
            self.setStyleSheet(
                f"DropZone{{background:{C['surface1']};border:2px dashed {C['blue']};"
                f"border-radius:14px;}}")
        else:
            self.setStyleSheet(
                f"DropZone{{background:{C['mantle']};border:2px dashed {C['surface2']};"
                f"border-radius:14px;}}")

    def mark_ok(self, filename):
        self._ok = True
        self.icon_lbl.setText("✅")
        self.lbl_file.setText(filename)
        self.lbl_file.setStyleSheet(f"color:{C['green']};font-size:13px;font-weight:bold;background:transparent;")
        self.lbl_hint.setText("Fichier chargé avec succès")
        self._refresh_style()

    def mark_loading(self):
        self._ok = False; self._hover = False
        self.icon_lbl.setText("⏳")
        self.lbl_hint.setText("Chargement en cours…")
        self._refresh_style()

    def mark_idle(self):
        self._ok = False; self._hover = False
        self.icon_lbl.setText("📂")
        self.lbl_file.setText("Aucun fichier sélectionné")
        self.lbl_file.setStyleSheet(f"color:{C['subtext']};font-size:13px;background:transparent;")
        self.lbl_hint.setText("Glissez un fichier CSV ici")
        self._refresh_style()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            if any(u.toLocalFile().lower().endswith(".csv")
                   for u in e.mimeData().urls()):
                e.acceptProposedAction()
                self._hover = True; self._refresh_style(); return
        e.ignore()

    def dragLeaveEvent(self, e):
        self._hover = False; self._refresh_style()

    def dropEvent(self, e):
        self._hover = False; self._refresh_style()
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if p.lower().endswith(".csv"):
                self.file_dropped.emit(p); return


# page d'import / export des donnees
class PageImport(QWidget):
    data_loaded = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._load_thread = None
        self._val_rows = self._val_cols = self._val_nan = self._val_size = None
        self._build()

    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(32,24,32,24); root.setSpacing(16)

        hdr = QHBoxLayout()
        left = QVBoxLayout(); left.setSpacing(4)
        left.addWidget(label_title("Import / Export"))
        left.addWidget(label_sub("Chargez votre fichier CSV — glisser-déposer ou cliquez sur Parcourir"))
        hdr.addLayout(left); hdr.addStretch()
        icon = QLabel("🫀"); icon.setStyleSheet("font-size:48px;")
        hdr.addWidget(icon)
        root.addLayout(hdr)
        root.addWidget(sep())

        self.drop_zone = DropZone()
        self.drop_zone.setMinimumHeight(170)
        self.drop_zone.btn_open.clicked.connect(self._browse_file)
        self.drop_zone.file_dropped.connect(self._start_load)
        root.addWidget(self.drop_zone)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet(
            f"QProgressBar{{background:{C['surface0']};border-radius:3px;border:none;}}"
            f"QProgressBar::chunk{{background:{C['blue']};border-radius:3px;}}"
        )
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        self.lbl_progress = QLabel("")
        self.lbl_progress.setAlignment(Qt.AlignCenter)
        self.lbl_progress.setStyleSheet(f"color:{C['blue']};font-size:11px;")
        self.lbl_progress.setVisible(False)
        root.addWidget(self.lbl_progress)

        stats_row = QHBoxLayout(); stats_row.setSpacing(14)
        self._card_rows, self._val_rows = stat_card("Lignes",       "—")
        self._card_cols, self._val_cols = stat_card("Colonnes",     "—")
        self._card_nan,  self._val_nan  = stat_card("Valeurs NaN",  "—", C["yellow"])
        self._card_size, self._val_size = stat_card("Taille fichier","—")
        for c in [self._card_rows, self._card_cols, self._card_nan, self._card_size]:
            stats_row.addWidget(c)
        root.addLayout(stats_row)

        root.addWidget(sep())
        self.lbl_cols = QLabel("")
        self.lbl_cols.setWordWrap(True)
        self.lbl_cols.setStyleSheet(f"color:{C['subtext']};font-size:11px;")
        root.addWidget(self.lbl_cols)

        exp_grp = QGroupBox("Export")
        exp_lay = QHBoxLayout(exp_grp); exp_lay.setSpacing(12)
        b_exp_clean = btn("Exporter données nettoyées (.csv)", "success")
        b_exp_clean.clicked.connect(lambda: self._export(clean=True))
        b_exp_raw = btn("Exporter données brutes (.csv)")
        b_exp_raw.clicked.connect(lambda: self._export(clean=False))
        exp_lay.addWidget(b_exp_clean); exp_lay.addWidget(b_exp_raw); exp_lay.addStretch()
        root.addWidget(exp_grp)

        self.log = QTextEdit(); self.log.setReadOnly(True)
        self.log.setMaximumHeight(100)
        self.log.setPlaceholderText("Journal des opérations…")
        root.addWidget(self.log)
        root.addStretch()

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir CSV", "", "CSV (*.csv)")
        if path: self._start_load(path)

    def _start_load(self, path: str):
        if self._load_thread and self._load_thread.isRunning():
            return
        self._log(f"Chargement : {path}")
        self.drop_zone.mark_loading()
        self.drop_zone.btn_open.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.lbl_progress.setVisible(True)
        self.lbl_progress.setText("Initialisation…")
        self._load_thread = LoadThread(path)
        self._load_thread.progress.connect(self.lbl_progress.setText)
        self._load_thread.finished.connect(self._on_load_done)
        self._load_thread.error.connect(self._on_load_error)
        self._load_thread.start()

    def _on_load_done(self, df, path):
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)
        self.drop_zone.btn_open.setEnabled(True)
        self.drop_zone.mark_ok(os.path.basename(path))
        AD.df_raw = df; AD.df_working = df.copy(); AD.file_path = path
        self._update_stats(df, path)
        AD.notify(); self.data_loaded.emit()
        self._log(f"Chargé — {len(df):,} lignes × {df.shape[1]} colonnes.")

    def _on_load_error(self, msg):
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)
        self.drop_zone.btn_open.setEnabled(True)
        self.drop_zone.mark_idle()
        self._log(f"ERREUR : {msg}")
        QMessageBox.critical(self, "Erreur de chargement", msg)

    def _update_stats(self, df, path):
        size_kb  = os.path.getsize(path) / 1024
        size_str = f"{size_kb/1024:.1f} Mo" if size_kb > 1024 else f"{size_kb:.0f} Ko"
        nans     = df.isnull().sum().sum()
        self._val_rows.setText(f"{len(df):,}")
        self._val_cols.setText(str(df.shape[1]))
        self._val_nan.setText(f"{nans:,}")
        self._val_size.setText(size_str)
        self.lbl_cols.setText("Colonnes : " + "  ·  ".join(df.columns.tolist()))

    def _export(self, clean=True):
        df = AD.df_working if (clean and AD.df_working is not None) else AD.df_raw
        if df is None:
            QMessageBox.warning(self, "Attention", "Aucune donnée chargée."); return
        path, _ = QFileDialog.getSaveFileName(self, "Enregistrer", "", "CSV (*.csv)")
        if path:
            df.to_csv(path, index=False)
            self._log(f"Exporté : {path}  ({len(df):,} lignes)")

    def _log(self, msg):
        self.log.append(msg)

# page tableau pr visualiser le dataset
class PageTableau(QWidget):
    ROWS_PER_PAGE = 50

    def __init__(self):
        super().__init__()
        self._page = 0
        self._sort_col  = -1
        self._sort_order = Qt.AscendingOrder
        self._search_str = ""
        self._filtered_df: pd.DataFrame = None
        self._build()

    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(24,20,24,20); root.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.addWidget(label_title("Tableau des données"))
        hdr.addStretch()
        self.lbl_info = QLabel("—")
        self.lbl_info.setStyleSheet(f"color:{C['subtext']}; font-size:11px;")
        hdr.addWidget(self.lbl_info)
        root.addLayout(hdr)
        root.addWidget(sep())

        toolbar = QHBoxLayout(); toolbar.setSpacing(10)
        self.search = QLineEdit(); self.search.setPlaceholderText("  Rechercher...")
        self.search.setFixedHeight(34); self.search.textChanged.connect(self._on_search)
        toolbar.addWidget(self.search, 3)

        self.col_filter = QComboBox(); self.col_filter.addItem("Toutes les colonnes")
        self.col_filter.setFixedHeight(34)
        self.col_filter.currentIndexChanged.connect(self._refresh)
        toolbar.addWidget(self.col_filter, 2)

        b_nan = btn("  Seulement NaN  ")
        b_nan.setCheckable(True); b_nan.setFixedHeight(34)
        b_nan.toggled.connect(self._filter_nan)
        toolbar.addWidget(b_nan)

        toolbar.addStretch()

        self.rows_combo = QComboBox()
        for n in [25, 50, 100, 200]: self.rows_combo.addItem(f"{n} lignes/page", n)
        self.rows_combo.setCurrentIndex(1)
        self.rows_combo.currentIndexChanged.connect(self._refresh)
        self.rows_combo.setFixedHeight(34)
        toolbar.addWidget(QLabel("Afficher :"))
        toolbar.addWidget(self.rows_combo)
        root.addLayout(toolbar)

        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().sectionClicked.connect(self._on_header_click)
        self.table.setSortingEnabled(False)
        root.addWidget(self.table, 1)

        pag = QHBoxLayout(); pag.setSpacing(8)
        self.btn_first = btn("⏮ Premier")
        self.btn_prev  = btn("◀ Précédent")
        self.btn_next  = btn("Suivant ▶")
        self.btn_last  = btn("Dernier ⏭")
        self.lbl_page  = QLabel("Page — / —")
        self.lbl_page.setStyleSheet(f"color:{C['blue']}; font-weight:bold;")
        self.lbl_page.setAlignment(Qt.AlignCenter)
        for b in [self.btn_first, self.btn_prev]:
            pag.addWidget(b)
        pag.addStretch()
        pag.addWidget(self.lbl_page)
        pag.addStretch()
        for b in [self.btn_next, self.btn_last]:
            pag.addWidget(b)
        self.btn_first.clicked.connect(lambda: self._go_page(0))
        self.btn_prev.clicked.connect( lambda: self._go_page(self._page - 1))
        self.btn_next.clicked.connect( lambda: self._go_page(self._page + 1))
        self.btn_last.clicked.connect( lambda: self._go_page(self._max_page()))
        root.addLayout(pag)
        self._nan_only = False

    def refresh_data(self):
        if AD.df_working is None: return
        self.col_filter.blockSignals(True)
        self.col_filter.clear()
        self.col_filter.addItem("Toutes les colonnes")
        for c in AD.df_working.columns:
            self.col_filter.addItem(c)
        self.col_filter.blockSignals(False)
        self._page = 0
        self._refresh()

    def _on_search(self, text):
        self._search_str = text.lower()
        self._page = 0
        self._refresh()

    def _filter_nan(self, checked):
        self._nan_only = checked
        self._page = 0
        self._refresh()

    def _on_header_click(self, idx):
        if self._sort_col == idx:
            self._sort_order = Qt.DescendingOrder if self._sort_order == Qt.AscendingOrder else Qt.AscendingOrder
        else:
            self._sort_col   = idx
            self._sort_order = Qt.AscendingOrder
        self._page = 0
        self._refresh()

    def _get_filtered(self) -> pd.DataFrame:
        df = AD.df_working.copy() if AD.df_working is not None else pd.DataFrame()
        if df.empty: return df

        col_sel = self.col_filter.currentText()
        if self._nan_only:
            mask = df.isnull().any(axis=1)
            df   = df[mask]

        if self._search_str:
            if col_sel != "Toutes les colonnes" and col_sel in df.columns:
                mask = df[col_sel].astype(str).str.lower().str.contains(self._search_str, na=False)
            else:
                mask = df.apply(lambda r: any(self._search_str in str(v).lower() for v in r), axis=1)
            df = df[mask]

        if self._sort_col >= 0 and self._sort_col < len(df.columns):
            col = df.columns[self._sort_col]
            df  = df.sort_values(col, ascending=(self._sort_order == Qt.AscendingOrder), na_position="last")
        return df

    def _max_page(self) -> int:
        rpp  = self.rows_combo.currentData() or 50
        total = len(self._filtered_df) if self._filtered_df is not None else 0
        return max(0, (total - 1) // rpp)

    def _go_page(self, page):
        self._page = max(0, min(page, self._max_page()))
        self._populate_table()

    def _refresh(self):
        self._filtered_df = self._get_filtered()
        total = len(self._filtered_df)
        n_all = len(AD.df_working) if AD.df_working is not None else 0
        self.lbl_info.setText(f"{total:,} / {n_all:,} lignes affichées")
        self._page = min(self._page, self._max_page())
        self._populate_table()

    def _populate_table(self):
        if AD.df_working is None:
            self.table.setRowCount(0); self.table.setColumnCount(0); return
        df   = self._filtered_df if self._filtered_df is not None else self._get_filtered()
        rpp  = self.rows_combo.currentData() or 50
        start = self._page * rpp
        chunk = df.iloc[start:start + rpp]

        self.table.blockSignals(True)
        cols = list(chunk.columns)
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(chunk))
        self.table.setHorizontalHeaderLabels(cols)

        nan_cols = {c: chunk[c].isnull() for c in cols}
        for ri, (_, row) in enumerate(chunk.iterrows()):
            for ci, col in enumerate(cols):
                val = row[col]
                is_nan = nan_cols[col].iloc[ri]
                txt = "" if is_nan else str(val)
                item = QTableWidgetItem(txt)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if is_nan:
                    item.setBackground(QBrush(QColor(C["red"]).darker(160)))
                    item.setText("NaN")
                    item.setForeground(QBrush(QColor(C["red"])))
                self.table.setItem(ri, ci, item)

        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.blockSignals(False)

        total  = len(df)
        rpp    = rpp
        pages  = max(1, (total - 1) // rpp + 1)
        self.lbl_page.setText(f"Page {self._page+1} / {pages}  ({total:,} lignes)")

GRAPH_CATS = [("Distributions", [("Histogramme facetté — Âge × Sexe + KDE",   "histo_facet"),
        ("Donut imbriqué — HA × Sexe",                "donut_nested"),
        ("Courbe de risque — Taux HA / Âge (IC 95%)", "curve_risk"),]),
    ("Comparaison", [("Boîtes à moustaches — Âge × HA × Sexe",    "box_multi"),
        ("Violin split — Âge × HA (M/F)",             "violin_split"),
        ("Camembert — Facteurs de risque HA+",         "pie_factors"),
        ("Barres 100% empilées — HA par âge",         "bar_stacked100"),]),
    ("Corrélation", [
        ("Heatmap corrélations numériques",            "heatmap"),
        ("Hexbin densité — Âge vs Pression",          "scatter_age_bp"),
        ("Courbes superposées — Risque par groupe",   "curve_multi"),
    ]),("Facteurs HA", [
        ("Taux HA par facteur (interactif)",           "bar_multi"),]),
]

BAR_MULTI_VARS = {"Région": "Region",
"Tranche d'âge": "Age_Group",
"Sexe":"Gender",
"Cholestérol":"Cholesterol_Level",
"Activité physique": "Physical_Activity",
"Niveau de stress": "Stress_Level",
"Hypertension":  "Hypertension",
"Tabagisme":"Smoking_Status",
"Diabète":"Diabetes",
"Revenu": "Income_Level",
"Éducation":"Education_Level",
"Usage MTC":"TCM_Use",}

FILTER_COLS = {"Sexe": "Gender", "Région": "Region", "Tabagisme": "Smoking_Status",
    "Hypertension": "Hypertension", "Diabète": "Diabetes",
    "Activité": "Physical_Activity", "Stress": "Stress_Level",
    "Cholestérol": "Cholesterol_Level", "Revenu": "Income_Level",
    "Rural/Urbain": "Rural_or_Urban", "Heart Attack": "Heart_Attack",}
BAR_MAP = { "bar_region": "Region",        "bar_age_group": "Age_Group",
    "bar_gender": "Gender",        "bar_chol":       "Cholesterol_Level",
    "bar_activity":"Physical_Activity","bar_stress":  "Stress_Level",
    "bar_hyper":  "Hypertension",  "bar_smoke":      "Smoking_Status",
    "bar_diab":   "Diabetes",      "bar_income":     "Income_Level",
    "bar_edu":    "Education_Level","bar_tcm":        "TCM_Use",}

GRAPH_ORDER =[
    (cat, label, gtype)
    for cat, graphs in GRAPH_CATS
    for label, gtype in graphs]

# page visu avec caroussels de graphes
class PageVisu(QWidget):
    def __init__(self):
        super().__init__()
        self._df_enriched = None
        self._graph_idx   = 0
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(350)
        self._debounce.timeout.connect(self._render)
        self._build()

    def _build(self):
        root = QHBoxLayout(self); root.setContentsMargins(0,0,0,0); root.setSpacing(0)

        sidebar = QWidget(); sidebar.setFixedWidth(222)
        sidebar.setStyleSheet(
            f"background:{C['mantle']}; border-right:1px solid {C['surface1']};"
        )
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(10, 12, 10, 10); sb.setSpacing(5)

        h_row = QHBoxLayout()
        h_row.addWidget(QLabel("FILTRES",
            styleSheet=f"color:{C['blue']};font-size:12px;font-weight:bold;"))
        h_row.addStretch()
        b_rst = QPushButton("✕ Reset")
        b_rst.setFixedHeight(22); b_rst.setFixedWidth(58)
        b_rst.setCursor(Qt.PointingHandCursor)
        b_rst.setStyleSheet(
            f"QPushButton{{background:{C['surface0']};color:{C['red']};border:none;"
            f"font-size:10px;border-radius:4px;}}"
            f"QPushButton:hover{{background:{C['surface1']};}}"
        )
        b_rst.clicked.connect(self._reset_filters)
        h_row.addWidget(b_rst)
        sb.addLayout(h_row)

        self.active_tags = QLabel("Aucun filtre actif")
        self.active_tags.setWordWrap(True)
        self.active_tags.setFixedHeight(32)
        self.active_tags.setStyleSheet(
            f"color:{C['yellow']};font-size:9px;font-style:italic;"
            f"background:{C['surface0']};border-radius:4px;padding:3px 6px;"
        )
        sb.addWidget(self.active_tags)
        sb.addWidget(sep())

        scroll_f = QScrollArea(); scroll_f.setWidgetResizable(True)
        scroll_f.setStyleSheet("border:none;background:transparent;")
        scroll_f.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        filt_w = QWidget(); filt_w.setStyleSheet("background:transparent;")
        fl = QFormLayout(filt_w)
        fl.setSpacing(5); fl.setContentsMargins(0, 4, 4, 4)
        fl.setLabelAlignment(Qt.AlignRight)

        self.filter_vars: dict = {}
        for label, col in FILTER_COLS.items():
            lbl = QLabel(label + " :")
            lbl.setStyleSheet(f"color:{C['subtext']};font-size:10px;")
            cb = QComboBox(); cb.setFixedHeight(25)
            cb.setStyleSheet("font-size:10px;")
            cb.currentIndexChanged.connect(self._schedule_render)
            self.filter_vars[col] = cb
            fl.addRow(lbl, cb)

        age_lbl = QLabel("Âge :")
        age_lbl.setStyleSheet(f"color:{C['subtext']};font-size:10px;")
        age_w = QWidget(); age_w.setStyleSheet("background:transparent;")
        ar = QHBoxLayout(age_w); ar.setContentsMargins(0,0,0,0); ar.setSpacing(4)
        self.age_min = QSpinBox(); self.age_min.setRange(0,120); self.age_min.setValue(0)
        self.age_max = QSpinBox(); self.age_max.setRange(0,120); self.age_max.setValue(120)
        for sp in (self.age_min, self.age_max):
            sp.setFixedHeight(25); sp.setFixedWidth(52)
            sp.setStyleSheet("font-size:10px;")
            sp.valueChanged.connect(self._schedule_render)
        ar.addWidget(self.age_min)
        ar.addWidget(QLabel("–", styleSheet=f"color:{C['subtext']};font-size:10px;"))
        ar.addWidget(self.age_max)
        fl.addRow(age_lbl, age_w)
        scroll_f.setWidget(filt_w)
        sb.addWidget(scroll_f, 1)

        sb.addWidget(sep())
        self.lbl_count = QLabel("—")
        self.lbl_count.setAlignment(Qt.AlignCenter)
        self.lbl_count.setStyleSheet(
            f"color:{C['green']};font-size:10px;font-weight:bold;padding:2px;"
        )
        sb.addWidget(self.lbl_count)
        root.addWidget(sidebar)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 8, 10, 4); rl.setSpacing(4)
        hr = QHBoxLayout(); hr.setSpacing(10)

        self.lbl_cat_badge = QLabel("")
        self.lbl_cat_badge.setFixedHeight(22)
        self.lbl_cat_badge.setStyleSheet(
            f"color:{C['base']};background:{C['blue']};border-radius:5px;"
            f"font-size:10px;font-weight:bold;padding:0 10px;"
        )
        hr.addWidget(self.lbl_cat_badge)

        self.lbl_graph_title = QLabel("—")
        self.lbl_graph_title.setStyleSheet(
            f"color:{C['text']};font-size:14px;font-weight:bold;"
        )
        hr.addWidget(self.lbl_graph_title, 1)

        self.bar_var_lbl = QLabel("Variable :")
        self.bar_var_lbl.setStyleSheet(f"color:{C['subtext']};font-size:11px;")
        self.bar_var_combo = QComboBox()
        self.bar_var_combo.addItems(list(BAR_MULTI_VARS.keys()))
        self.bar_var_combo.setFixedHeight(26)
        self.bar_var_combo.currentIndexChanged.connect(self._schedule_render)
        self.bar_var_lbl.setVisible(False)
        self.bar_var_combo.setVisible(False)
        hr.addWidget(self.bar_var_lbl)
        hr.addWidget(self.bar_var_combo)
        rl.addLayout(hr)

        self.canvas = MplCanvas(w=10, h=6)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setStyleSheet(f"background:{C['mantle']};color:{C['text']};border:none;")
        rl.addWidget(self.toolbar)
        rl.addWidget(self.canvas, 1)
        nav_bar = QWidget()
        nav_bar.setFixedHeight(56)
        nav_bar.setStyleSheet(f"background:{C['mantle']};border-top:1px solid {C['surface1']};")
        nav = QHBoxLayout(nav_bar)
        nav.setContentsMargins(14, 8, 14, 8); nav.setSpacing(14)

        _btn_ss = (f"QPushButton{{background:{C['surface0']};color:{C['blue']};"
            f"border:none;border-radius:8px;font-size:18px;font-weight:bold;}}"
            f"QPushButton:hover{{background:{C['blue']};color:{C['base']};}}"
            f"QPushButton:pressed{{background:{C['lavender']};}}")
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedSize(48, 38); self.btn_prev.setCursor(Qt.PointingHandCursor)
        self.btn_prev.setStyleSheet(_btn_ss)
        self.btn_prev.clicked.connect(self._prev_graph)
        nav.addWidget(self.btn_prev)

        nav.addStretch(1)

        self.nav_dots = QLabel("")
        self.nav_dots.setAlignment(Qt.AlignCenter)
        self.nav_dots.setStyleSheet(f"color:{C['blue']};font-size:13px;letter-spacing:3px;")
        nav.addWidget(self.nav_dots)

        self.nav_idx_lbl = QLabel("")
        self.nav_idx_lbl.setAlignment(Qt.AlignCenter)
        self.nav_idx_lbl.setStyleSheet(
            f"color:{C['subtext']};font-size:11px;min-width:40px;"
        )
        nav.addWidget(self.nav_idx_lbl)

        nav.addStretch(1)

        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedSize(48, 38); self.btn_next.setCursor(Qt.PointingHandCursor)
        self.btn_next.setStyleSheet(_btn_ss)
        self.btn_next.clicked.connect(self._next_graph)
        nav.addWidget(self.btn_next)

        rl.addWidget(nav_bar)

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color:{C['subtext']};font-size:10px;padding:1px 4px;")
        rl.addWidget(self.lbl_status)
        root.addWidget(right, 1)

        self._update_nav_ui()

    def _prev_graph(self):
        self._graph_idx = (self._graph_idx - 1) % len(GRAPH_ORDER)
        self._update_nav_ui()
        self._schedule_render()

    def _next_graph(self):
        self._graph_idx = (self._graph_idx + 1) % len(GRAPH_ORDER)
        self._update_nav_ui()
        self._schedule_render()

    def _update_nav_ui(self):
        cat, label, gtype = GRAPH_ORDER[self._graph_idx]
        n = len(GRAPH_ORDER)
        i = self._graph_idx
        self.lbl_cat_badge.setText(f"  {cat}  ")
        self.lbl_graph_title.setText(label)
        self.nav_dots.setText("".join("●" if j == i else "○" for j in range(n)))
        self.nav_idx_lbl.setText(f"{i+1} / {n}")
        is_multi = (gtype == "bar_multi")
        self.bar_var_lbl.setVisible(is_multi)
        self.bar_var_combo.setVisible(is_multi)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Left:
            self._prev_graph()
        elif event.key() == Qt.Key_Right:
            self._next_graph()
        else:
            super().keyPressEvent(event)

    def _schedule_render(self):
        self._debounce.start()

    def refresh_data(self):
        if AD.df_working is None: return
        try:
            self._df_enriched = enrich_df(AD.df_working)
        except Exception:
            self._df_enriched = AD.df_working.copy()

        for col, cb in self.filter_vars.items():
            cb.blockSignals(True)
            cb.clear(); cb.addItem("Tous")
            if col in self._df_enriched.columns:
                vals = sorted(self._df_enriched[col].dropna().astype(str).unique())
                cb.addItems(vals)
            cb.blockSignals(False)

        if "Age" in self._df_enriched.columns:
            amin = int(self._df_enriched["Age"].min())
            amax = int(self._df_enriched["Age"].max())
            for sp, v in ((self.age_min, amin), (self.age_max, amax)):
                sp.blockSignals(True)
                sp.setRange(amin, amax); sp.setValue(v)
                sp.blockSignals(False)
        self._render()

    def _reset_filters(self):
        for cb in self.filter_vars.values():
            cb.blockSignals(True); cb.setCurrentIndex(0); cb.blockSignals(False)
        if self._df_enriched is not None and "Age" in self._df_enriched.columns:
            amin = int(self._df_enriched["Age"].min())
            amax = int(self._df_enriched["Age"].max())
            for sp, v in ((self.age_min, amin), (self.age_max, amax)):
                sp.blockSignals(True); sp.setValue(v); sp.blockSignals(False)
        self.active_tags.setText("Aucun filtre actif")
        self._render()

    def _get_filtered(self) -> pd.DataFrame:
        if self._df_enriched is None: return pd.DataFrame()
        df = self._df_enriched.copy()
        if "Age" in df.columns:
            df = df[(df["Age"] >= self.age_min.value()) &
                    (df["Age"] <= self.age_max.value())]
        active = []
        for col, cb in self.filter_vars.items():
            v = cb.currentText()
            if v != "Tous" and col in df.columns:
                df = df[df[col].astype(str) == v]
                active.append(v)
        if self._df_enriched is not None and "Age" in self._df_enriched.columns:
            amin_d = int(self._df_enriched["Age"].min())
            amax_d = int(self._df_enriched["Age"].max())
            if self.age_min.value() != amin_d or self.age_max.value() != amax_d:
                active.append(f"Âge {self.age_min.value()}–{self.age_max.value()}")
        self.active_tags.setText(
            "  ·  ".join(active) if active else "Aucun filtre actif"
        )
        return df

    def _render(self):
        if self._df_enriched is None:
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot(111); ax.axis("off")
            ax.text(0.5, 0.5,
                    "Aucune donnée chargée.\nImporter un fichier CSV d'abord.",
                    ha="center", va="center", transform=ax.transAxes,
                    color=C["subtext"], fontsize=14)
            self.canvas.draw(); return

        df = self._get_filtered()
        n  = len(df)
        n_total = len(self._df_enriched)
        self.lbl_count.setText(f"{n:,} / {n_total:,} patients")

        if n == 0:
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot(111); ax.axis("off")
            ax.text(0.5, 0.5,
                    "Aucun patient avec ces filtres.\nModifiez les critères.",
                    ha="center", va="center", transform=ax.transAxes,
                    color=C["yellow"], fontsize=13)
            self.canvas.draw(); return

        _cat, _label, gtype = GRAPH_ORDER[self._graph_idx]
        self.canvas.fig.clear()
        ax = self.canvas.fig.add_subplot(111)
        draw_ok = True
        try:
            self._draw(ax, df, gtype)
        except Exception as e:
            draw_ok = False
            ax = self.canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Erreur rendu :\n{e}",
                    ha="center", va="center", transform=ax.transAxes,
                    color=C["red"], fontsize=10)
        _MULTI_PANEL = {"histo_facet"}
        if gtype not in _MULTI_PANEL:
            self.canvas.fig.subplots_adjust(
                left=0.12, right=0.96, bottom=0.11, top=0.93)
        self.canvas.draw()
        self.lbl_status.setText(f"  {n:,} patients  ·  {_label}")

    @staticmethod
    def _style(ax, title="", xlabel="", ylabel="", grid=True):
        ax.set_facecolor(C["base"])
        if title:
            ax.set_title(title, fontsize=13, fontweight="bold", color=C["text"], pad=14)
        if xlabel: ax.set_xlabel(xlabel, fontsize=10, color=C["subtext"], labelpad=8)
        if ylabel: ax.set_ylabel(ylabel, fontsize=10, color=C["subtext"], labelpad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C["surface1"])
        ax.spines["bottom"].set_color(C["surface1"])
        ax.tick_params(colors=C["subtext"], labelsize=9)
        if grid:
            ax.yaxis.grid(True, color=C["surface1"], alpha=0.5, linestyle="--", linewidth=0.7)
            ax.set_axisbelow(True)

    @staticmethod
    def _bar_colors(values, low_col=None, high_col=None):
        from matplotlib.colors import LinearSegmentedColormap
        low_col  = low_col  or C["teal"]
        high_col = high_col or C["red"]
        cmap = LinearSegmentedColormap.from_list("rg", [low_col, C["yellow"], high_col])
        if values.max() == values.min(): return [cmap(0.5)] * len(values)
        norm = (values - values.min()) / (values.max() - values.min())
        return [cmap(v) for v in norm]

    def _sub(self, ax, title="", xlabel="", ylabel=""):
        ax.set_facecolor(C["base"])
        for sp in ["top","right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left","bottom"]:
            ax.spines[sp].set_color(C["surface1"])
        ax.tick_params(colors=C["subtext"], labelsize=8)
        ax.set_title(title, color=C["text"], fontsize=10, fontweight="bold", pad=5)
        ax.set_xlabel(xlabel, color=C["subtext"], fontsize=9)
        ax.set_ylabel(ylabel, color=C["subtext"], fontsize=9)
        ax.yaxis.label.set_color(C["subtext"])
        ax.xaxis.label.set_color(C["subtext"])

    def _draw(self, ax, df, gtype):
        from scipy.stats import gaussian_kde

        if gtype == "histo_facet":
            fig = ax.figure; fig.clear()
            genders = sorted(df["Gender"].dropna().unique()) \
                      if "Gender" in df.columns else ["(tous)"]
            n_g  = max(len(genders), 1)
            gs   = fig.add_gridspec(1, n_g, wspace=0.06,
                                    left=0.08, right=0.96, top=0.88, bottom=0.11)
            g_colors = [C["blue"], C["mauve"], C["peach"], C["green"]]
            bins = np.linspace(df["Age"].min(), df["Age"].max(), 32)
            for i, gender in enumerate(genders):
                axi = fig.add_subplot(gs[i])
                sub_df = df[df["Gender"]==gender] if "Gender" in df.columns else df
                for ha, ha_col, ha_lbl in [("No",PALETTE["No"],"Non HA"),
                                            ("Yes",PALETTE["Yes"],"HA+")]:
                    vals = sub_df[sub_df["Heart_Attack"]==ha]["Age"].dropna().values
                    if len(vals) < 2: continue
                    axi.hist(vals, bins=bins, alpha=0.40, color=ha_col,
                             edgecolor="none", density=True, label=ha_lbl)
                    if len(vals) > 5:
                        kde = gaussian_kde(vals, bw_method=0.35)
                        xs  = np.linspace(bins[0], bins[-1], 300)
                        ys  = kde(xs)
                        axi.plot(xs, ys, color=ha_col, lw=2.0)
                        axi.fill_between(xs, ys, alpha=0.10, color=ha_col)
                    axi.axvline(np.median(vals), color=ha_col, lw=1.1, ls=":")
                gc = g_colors[i % len(g_colors)]
                self._sub(axi, gender, "Âge (ans)", "Densité" if i==0 else "")
                if i > 0: axi.tick_params(labelleft=False)
                axi.spines["left"].set_color(gc if i==0 else C["surface1"])
                leg = axi.legend(fontsize=8, framealpha=0.1,
                                 edgecolor=C["surface1"])
                if leg:
                    for t in leg.get_texts(): t.set_color(C["text"])
            fig.suptitle("Histogramme des âges par sexe et statut cardiaque",
                         color=C["text"], fontsize=13, fontweight="bold", y=0.97)

        elif gtype == "donut_nested":
            ax.set_facecolor(C["base"])
            ha_counts = df["Heart_Attack"].value_counts()
            ha_order  = sorted(ha_counts.index)
            outer_sz  = [ha_counts.get(h, 0) for h in ha_order]
            outer_col = [PALETTE.get(h, "#aaa") for h in ha_order]
            g_col_map = {"Male": C["blue"], "Female": C["mauve"],
                         "Other": C["peach"], "Non-Binary": C["teal"]}
            inner_sz, inner_col = [], []
            for ha in ha_order:
                sub = df[df["Heart_Attack"]==ha]
                gc  = sub["Gender"].value_counts() if "Gender" in sub else {}
                for g in sorted(gc.index):
                    inner_sz.append(gc[g])
                    inner_col.append(g_col_map.get(g, C["sky"]))
            wedges_out, _ = ax.pie(
                outer_sz, radius=1.0, colors=outer_col, startangle=90,
                wedgeprops=dict(width=0.38, edgecolor=C["base"], linewidth=2.5)
            )
            tot = sum(outer_sz)
            for wd, sz in zip(wedges_out, outer_sz):
                ang = (wd.theta1 + wd.theta2) / 2
                rx  = 0.81 * np.cos(np.radians(ang))
                ry  = 0.81 * np.sin(np.radians(ang))
                ax.text(rx, ry, f"{sz/tot*100:.1f}%", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=C["base"])
            if inner_sz:
                ax.pie(inner_sz, radius=0.58, colors=inner_col, startangle=90,
                       wedgeprops=dict(width=0.34, edgecolor=C["base"], linewidth=1.5))
            ax.text(0, 0, f"{len(df):,}\npatients", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=C["text"])
            from matplotlib.patches import Patch
            leg1 = ax.legend(
                wedges_out,
                [f"HA={'Non' if h=='No' else 'Oui'}  ({ha_counts.get(h,0):,})"
                 for h in ha_order],
                title="Statut HA", loc="lower left",
                bbox_to_anchor=(-0.18, -0.16),
                framealpha=0.1, edgecolor=C["surface1"], fontsize=9
            )
            for t in leg1.get_texts(): t.set_color(C["text"])
            leg1.get_title().set_color(C["blue"])
            genders_uniq = sorted(set(
                g for ha in ha_order
                for g in (df[df["Heart_Attack"]==ha]["Gender"].dropna().unique()
                           if "Gender" in df else [])
            ))
            patches = [Patch(facecolor=g_col_map.get(g, C["sky"]), label=g)
                       for g in genders_uniq]
            leg2 = ax.legend(handles=patches, title="Sexe (anneau int.)",
                             loc="lower right", bbox_to_anchor=(1.18, -0.16),
                             framealpha=0.1, edgecolor=C["surface1"], fontsize=9)
            for t in leg2.get_texts(): t.set_color(C["text"])
            leg2.get_title().set_color(C["mauve"])
            ax.add_artist(leg1)
            ax.set_title("Donut imbriqué — HA (anneau ext.) × Sexe (anneau int.)",
                         fontsize=12, fontweight="bold", color=C["text"], pad=14)

        elif gtype == "curve_risk":
            order_all = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
            df2 = df.copy(); df2["Age_Group"] = df2["Age_Group"].astype(str)
            groups = [g for g in order_all if g in df2["Age_Group"].unique()]
            if len(groups) < 2:
                ax.text(0.5,0.5,"Pas assez de groupes d'âge",ha="center",
                        va="center",transform=ax.transAxes,color=C["subtext"]); return
            rates, ci_lo, ci_hi, ns = [], [], [], []
            for g in groups:
                sub = df2[df2["Age_Group"]==g]["HA_Binary"].dropna()
                n, p = len(sub), sub.mean() if len(sub)>0 else 0
                ns.append(n); rates.append(p*100)
                if n > 0:
                    z, pp = 1.96, p
                    denom  = 1 + z**2/n
                    center = (pp + z**2/(2*n)) / denom
                    delta  = z*np.sqrt(pp*(1-pp)/n + z**2/(4*n**2)) / denom
                    ci_lo.append(max(0,(center-delta)*100))
                    ci_hi.append(min(100,(center+delta)*100))
                else:
                    ci_lo.append(0); ci_hi.append(0)
            x = np.arange(len(groups))
            ax.fill_between(x, ci_lo, ci_hi, alpha=0.17, color=C["red"],
                            label="IC 95% (Wilson)")
            ax.plot(x, rates, color=C["red"], lw=2.8,
                    marker="o", markersize=8,
                    markerfacecolor=C["base"], markeredgecolor=C["red"],
                    markeredgewidth=2.2, zorder=5)
            max_n = max(ns) if ns else 1
            for xi, (r, n, cl, ch) in enumerate(zip(rates, ns, ci_lo, ci_hi)):
                s = 50 + (n/max_n)*220
                ax.scatter(xi, r, s=s, color=C["red"], alpha=0.20, zorder=3)
                ax.text(xi, ch+1.2, f"{r:.1f}%",
                        ha="center", va="bottom", fontsize=8,
                        fontweight="bold", color=C["text"])
                ax.text(xi, cl-1.8, f"n={n:,}",
                        ha="center", va="top", fontsize=7, color=C["subtext"])
            ax.set_xticks(x)
            ax.set_xticklabels(groups, fontsize=9)
            lo = max(0, min(ci_lo)-6); hi = min(100, max(ci_hi)+9)
            ax.set_ylim(lo, hi)
            self._style(ax, "Courbe de risque d'infarctus par tranche d'âge",
                        "Tranche d'âge", "Taux HA (%)")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"], fontsize=9)
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "box_multi":
            if "Gender" not in df.columns:
                ax.text(0.5,0.5,"Colonne Gender manquante",ha="center",va="center",
                        transform=ax.transAxes,color=C["subtext"]); return
            genders = sorted(df["Gender"].dropna().unique())
            ha_vals = ["No","Yes"]
            g_col   = {"Male":C["blue"],"Female":C["mauve"],"Other":C["peach"]}
            data, pos_l, col_l = [], [], []
            group_centers, group_lbls = [], []
            p = 0
            for ha in ha_vals:
                gc = p + (len(genders)-1)*0.5
                group_centers.append(gc); group_lbls.append(f"HA={'Non' if ha=='No' else 'Oui'}")
                for g in genders:
                    sub = df[(df["Heart_Attack"]==ha)&(df["Gender"]==g)]["Age"].dropna().values
                    data.append(sub); pos_l.append(p)
                    col_l.append(PALETTE.get(ha, g_col.get(g, C["teal"])))
                    p += 1
                p += 0.6
            bp = ax.boxplot(data, positions=pos_l, patch_artist=True,
                            notch=True, widths=0.52,
                            medianprops=dict(color="white",lw=2.2),
                            whiskerprops=dict(color=C["surface2"],lw=1.2),
                            capprops=dict(color=C["surface2"],lw=1.5),
                            flierprops=dict(marker=".",markersize=2.5,
                                            markerfacecolor=C["surface2"],alpha=0.25))
            for patch, c in zip(bp["boxes"], col_l):
                patch.set_facecolor(c); patch.set_alpha(0.72)
            for pi, vals, c in zip(pos_l, data, col_l):
                if len(vals)==0: continue
                ns   = min(250, len(vals))
                samp = vals[np.random.choice(len(vals), ns, replace=False)]
                jit  = np.random.uniform(-0.14, 0.14, ns)
                ax.scatter(pi+jit, samp, alpha=0.10, s=5, color=c, zorder=2)
            y0 = ax.get_ylim()[0]
            for c, lbl in zip(group_centers, group_lbls):
                ax.text(c, y0-2.5, lbl, ha="center", va="top",
                        fontsize=9, fontweight="bold", color=C["text"])
            ax.set_xticks(pos_l)
            ax.set_xticklabels([g for _ in ha_vals for g in genders],
                               fontsize=8, rotation=15)
            self._style(ax, "Âge selon le statut HA et le sexe (boîtes à moustaches)",
                        "", "Âge (ans)")
            from matplotlib.patches import Patch
            ha_patches = [Patch(facecolor=PALETTE.get(h,"#aaa"),
                                label=f"HA={'Non' if h=='No' else 'Oui'}")
                          for h in ha_vals]
            leg = ax.legend(handles=ha_patches, framealpha=0.15,
                            edgecolor=C["surface1"], fontsize=9)
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "violin_split":
            ax.set_facecolor(C["base"])
            order_all = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
            df2 = df.copy(); df2["Age_Group"] = df2["Age_Group"].astype(str)
            order_ex = [o for o in order_all if o in df2["Age_Group"].unique()]
            if not order_ex:
                ax.text(0.5,0.5,"Pas assez de données",ha="center",va="center",
                        transform=ax.transAxes,color=C["subtext"]); return
            try:
                sns.violinplot(
                    data=df2, x="Age_Group", y="Age",
                    hue="Heart_Attack", order=order_ex,
                    split=True,
                    palette={"No":C["blue"],"Yes":C["red"]},
                    ax=ax, inner="quart", linewidth=1.0, alpha=0.82
                )
            except TypeError:
                sns.violinplot(
                    data=df2, x="Age_Group", y="Age",
                    hue="Heart_Attack", order=order_ex,
                    palette={"No":C["blue"],"Yes":C["red"]},
                    ax=ax, inner="quart", linewidth=1.0, alpha=0.82
                )
            self._style(ax, "Distribution de l'âge par tranche × HA (violin split)",
                        "Tranche d'âge", "Âge (ans)")
            ax.tick_params(axis="x", rotation=15)
            leg = ax.get_legend()
            if leg:
                leg.set_frame_on(True)
                leg.get_frame().set_facecolor(C["surface0"])
                leg.get_frame().set_edgecolor(C["surface1"])
                for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "pie_factors":
            ax.set_facecolor(C["base"])
            ha_pos = df[df["Heart_Attack"]=="Yes"]
            if len(ha_pos) < 5:
                ax.text(0.5,0.5,"Pas assez de patients HA+",ha="center",
                        va="center",transform=ax.transAxes,color=C["subtext"]); return
            factor_defs = [("Hypertension","Hypertension",lambda s: s=="Yes"),("Diabète","Diabetes",lambda s: s=="Yes"),
                ("Tabagisme","Smoking_Status",lambda s: s == "Smoker"),("Activité faible","Physical_Activity",lambda s: s=="Low"),
                ("Stress élevé","Stress_Level",lambda s: s=="High"),("Cholestérol élevé","Cholesterol_Level",lambda s: s=="High"),("Obésité","Obesity",lambda s: s=="Yes"),]
            sizes, labels = [], []
            f_colors = [C["red"],C["peach"],C["yellow"],C["green"],
                        C["mauve"],C["teal"],C["sky"]]
            for lbl, col_f, pred in factor_defs:
                if col_f not in ha_pos.columns: continue
                n = ha_pos[col_f].astype(str).map(pred).sum()
                if n > 0:
                    sizes.append(int(n)); labels.append(lbl)
            if not sizes:
                ax.text(0.5,0.5,"Données insuffisantes",ha="center",va="center",
                        transform=ax.transAxes,color=C["subtext"]); return
            explode = [0.04]*len(sizes)
            wedges, texts, autos = ax.pie(sizes, labels=None, autopct="%1.1f%%",
                colors=f_colors[:len(sizes)], startangle=140,
                pctdistance=0.78, explode=explode,
                wedgeprops=dict(edgecolor=C["base"], linewidth=2))
            for at in autos:
                at.set_color(C["base"]); at.set_fontsize(9)
                at.set_fontweight("bold")
            ax.legend(wedges,
                      [f"{l}  ({s:,}  —  {s/len(ha_pos)*100:.1f}%)"
                       for l,s in zip(labels,sizes)],
                      loc="lower center", bbox_to_anchor=(0.5,-0.14),
                      ncol=2, framealpha=0.1, edgecolor=C["surface1"],
                      fontsize=8.5, labelcolor=C["text"])
            ax.set_title(f"Facteurs de risque chez les patients HA+  (n={len(ha_pos):,})",fontsize=12, fontweight="bold", color=C["text"], pad=14)

        elif gtype == "bar_stacked100":
            order_all = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
            df2 = df.copy(); df2["Age_Group"] = df2["Age_Group"].astype(str)
            groups = [g for g in order_all if g in df2["Age_Group"].unique()]
            if not groups: return
            no_pct, yes_pct, totals = [], [], []
            for g in groups:
                sub = df2[df2["Age_Group"]==g]
                n   = len(sub)
                totals.append(n)
                p   = (sub["Heart_Attack"]=="Yes").sum()/n*100 if n else 0
                yes_pct.append(p); no_pct.append(100-p)
            x = np.arange(len(groups)); w = 0.62
            ax.bar(x, no_pct,  width=w, label="Non HA",
                   color=PALETTE["No"],  alpha=0.85,
                   edgecolor=C["base"], linewidth=0.5)
            ax.bar(x, yes_pct, width=w, bottom=no_pct, label="HA+",
                   color=PALETTE["Yes"], alpha=0.85,
                   edgecolor=C["base"], linewidth=0.5)
            for xi, (np_, yp, tot) in enumerate(zip(no_pct, yes_pct, totals)):
                if yp > 3.5:
                    ax.text(xi, np_+yp/2, f"{yp:.1f}%",
                            ha="center", va="center",
                            fontsize=9, fontweight="bold", color="white")
                ax.text(xi, 102, f"n={tot:,}",
                        ha="center", va="bottom", fontsize=7.5, color=C["subtext"])
            ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
            ax.set_ylim(0, 112)
            ax.set_yticks([0,25,50,75,100])
            ax.set_yticklabels(["0%","25%","50%","75%","100%"])
            self._style(ax, "Répartition HA / Non-HA par tranche d'âge (100% empilé)",
                        "Tranche d'âge", "Proportion (%)")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"],
                            fontsize=9, loc="upper left")
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "heatmap":
            ax.set_facecolor(C["base"])
            dfc = df.select_dtypes(include=["number"]).copy()
            for c in df.select_dtypes("object").columns:
                try: dfc[c] = LabelEncoder().fit_transform(df[c].astype(str))
                except: pass
            dfc.drop(columns=["HA_Binary"], errors="ignore", inplace=True)
            corr  = dfc.corr()
            mask  = np.triu(np.ones_like(corr, dtype=bool))
            annot = corr.copy().map(
                lambda v: f"{v:.2f}" if abs(v) >= 0.4 else "")
            sns.heatmap(corr, mask=mask, ax=ax, cmap="RdBu_r", center=0,
                        vmin=-1, vmax=1, linewidths=0.4, linecolor=C["surface0"],
                        annot=annot, fmt="", annot_kws={"size":7,"color":C["text"]},
                        cbar_kws={"shrink":0.65,"pad":0.02})
            ax.set_title("Heatmap de corrélation (|r|≥0.4 annoté)",
                         fontsize=12, fontweight="bold", color=C["text"], pad=12)
            ax.tick_params(axis="x", rotation=45, labelsize=8, colors=C["subtext"])
            ax.tick_params(axis="y", rotation=0,  labelsize=8, colors=C["subtext"])
            ax.collections[0].colorbar.ax.tick_params(labelsize=8, colors=C["subtext"])

        elif gtype == "scatter_age_bp":
            sample = df.sample(min(8000, len(df)), random_state=42)
            hb = ax.hexbin(sample["Age"], sample["Blood_Pressure"],
                           gridsize=40, cmap="YlOrRd", mincnt=1,linewidths=0.2, alpha=0.85)
            cb = self.canvas.fig.colorbar(hb, ax=ax, pad=0.01)
            cb.ax.tick_params(labelsize=8, colors=C["subtext"])
            cb.set_label("Densité", color=C["subtext"], fontsize=9)
            ax.axhline(140, color=C["red"],    lw=1.4, ls="--",alpha=0.8, label="HTA St.2 (140)")
            ax.axhline(130, color=C["yellow"], lw=1.2, ls=":",alpha=0.7, label="HTA St.1 (130)")
            ax.axvline(55,  color=C["mauve"],  lw=1.2, ls=":",alpha=0.7, label="Âge ≥55")
            self._style(ax, "Hexbin — Densité Âge × Pression artérielle","Âge (ans)", "Pression artérielle (mmHg)", grid=False)
            leg = ax.legend(fontsize=8, framealpha=0.15, edgecolor=C["surface1"])
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "curve_multi":
            order_all = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
            df2 = df.copy(); df2["Age_Group"] = df2["Age_Group"].astype(str)
            groups = [g for g in order_all if g in df2["Age_Group"].unique()]
            if len(groups) < 2:
                ax.text(0.5,0.5,"Pas assez de groupes",ha="center",va="center",transform=ax.transAxes,color=C["subtext"]); return
            subgroup_defs = [("HTA+","Hypertension","Yes",C["red"]),
                ("HTA-","Hypertension","No",C["blue"]),("Diabète+","Diabetes","Yes",C["peach"]),
                ("Fumeur","Smoking_Status","Smoker",C["yellow"]),("Stress élevé","Stress_Level","High",C["mauve"]),]
            x = np.arange(len(groups))
            global_rates = []
            for g in groups:
                sg = df2[df2["Age_Group"]==g]["HA_Binary"].dropna()
                global_rates.append(sg.mean()*100 if len(sg)>0 else np.nan)
            ax.plot(x, global_rates, color=C["subtext"], lw=1.4, ls="--",
                    alpha=0.6, label="Taux global", zorder=2)
            for lbl, col_f, val, color in subgroup_defs:
                if col_f not in df2.columns: continue
                sub = df2[df2[col_f].astype(str)==val]
                rates = np.array([
                    sub[sub["Age_Group"]==g]["HA_Binary"].dropna().mean()*100
                    if len(sub[sub["Age_Group"]==g])>0 else np.nan
                    for g in groups
                ], dtype=float)
                valid = ~np.isnan(rates)
                if valid.sum() < 2: continue
                ax.plot(x[valid], rates[valid], color=color, lw=2.2,
                        marker="o", markersize=6,
                        markerfacecolor=C["base"], markeredgecolor=color,
                        markeredgewidth=1.8, label=lbl, zorder=4)
                ax.fill_between(x[valid], rates[valid], global_rates,
                                where=valid, alpha=0.06, color=color)
                last = np.where(valid)[0][-1]
                ax.text(last+0.06, rates[last]+0.6, f"{rates[last]:.1f}%",
                        color=color, fontsize=7.5, va="bottom")
            ax.set_xticks(x)
            ax.set_xticklabels(groups, fontsize=9)
            self._style(ax, "Courbes de risque HA par groupe clinique et tranche d'âge",
                        "Tranche d'âge", "Taux HA (%)")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"],
                            fontsize=8.5, loc="upper left")
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "bar_multi":
            var_lbl = self.bar_var_combo.currentText()
            col     = BAR_MULTI_VARS.get(var_lbl, "Region")
            df2 = df.copy(); df2[col] = df2[col].astype(str)
            if "HA_Binary" not in df2.columns:
                ax.text(0.5,0.5,"Colonne HA_Binary manquante",ha="center",va="center",transform=ax.transAxes,color=C["red"]); return
            taux   = (df2.groupby(col)["HA_Binary"].mean()*100).sort_values(ascending=False)
            counts = df2.groupby(col).size().reindex(taux.index)
            if taux.empty:
                ax.text(0.5,0.5,"Pas assez de données",ha="center",va="center",
                        transform=ax.transAxes,color=C["subtext"]); return
            mean_all = df2["HA_Binary"].mean()*100
            bar_cols = self._bar_colors(taux.values)
            bars = ax.barh(range(len(taux)), taux.values,
                           color=bar_cols, height=0.62)
            ax.set_yticks(range(len(taux)))
            ax.set_yticklabels([str(v) for v in taux.index],
                               fontsize=9, color=C["text"])
            ax.invert_yaxis()
            ax.axvline(mean_all, color=C["yellow"], lw=1.6, ls="--",
                       label=f"Moy. {mean_all:.1f}%", zorder=5)
            for i, (bar, v, n) in enumerate(
                    zip(bars, taux.values, counts.values)):
                ax.text(v+0.4, i, f"{v:.1f}%  (n={n:,})",
                        va="center", fontsize=8, color=C["text"])
            ax.set_xlim(0, max(taux.values)*1.30)
            self._style(ax, f"Taux d'infarctus (%) par {var_lbl}",
                        "Taux (%)", "")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"], fontsize=9)
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype in BAR_MAP:
            col  = BAR_MAP[gtype]
            df2  = df.copy(); df2[col] = df2[col].astype(str)
            taux = (df2.groupby(col)["HA_Binary"].mean()*100).sort_values(ascending=False)
            if taux.empty:
                ax.text(0.5,0.5,"Pas assez de données",ha="center",va="center",
                        transform=ax.transAxes,color=C["subtext"]); return
            mean_all  = df2["HA_Binary"].mean()*100
            bar_cols  = self._bar_colors(taux.values)
            y_pos     = np.arange(len(taux))
            bars = ax.barh(y_pos, taux.values, height=0.6,
                           color=bar_cols, edgecolor=C["base"], linewidth=0.5)
            for i, (bar, val, cat) in enumerate(
                    zip(bars, taux.values, taux.index)):
                n_cat = df2[df2[col]==str(cat)].shape[0]
                ax.text(val+0.25, bar.get_y()+bar.get_height()/2,
                        f" {val:.1f}%  (n={n_cat:,})",
                        va="center", fontsize=8.5, color=C["text"])
            ax.axvline(mean_all, color=C["yellow"], lw=1.6, ls="--",
                       alpha=0.85, label=f"Moy. = {mean_all:.1f}%")
            ax.set_yticks(y_pos); ax.set_yticklabels(taux.index, fontsize=9)
            ax.set_xlim(0, taux.values.max()*1.52)
            col_clean = col.replace("_"," ").title()
            self._style(ax, f"Taux de Heart Attack par {col_clean}",
                        "Taux HA (%)", col_clean, grid=False)
            ax.xaxis.grid(True, color=C["surface1"], alpha=0.45,
                          linestyle="--", linewidth=0.7)
            ax.set_axisbelow(True)
            leg = ax.legend(fontsize=9, framealpha=0.15,
                            edgecolor=C["surface1"], loc="lower right")
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "pie_ha":
            counts = df["Heart_Attack"].value_counts()
            colors = [PALETTE.get(k, "#aaa") for k in counts.index]
            wedges, texts, autotexts = ax.pie(
                counts, labels=None, autopct="%1.1f%%",
                colors=colors, startangle=90, pctdistance=0.78,
                wedgeprops=dict(edgecolor=C["base"], linewidth=3, width=0.55)
            )
            for at in autotexts:
                at.set_color(C["base"]); at.set_fontsize(12); at.set_fontweight("bold")
            ax.text(0, 0, f"{len(df):,}\npatients", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=C["text"])
            ax.legend(wedges, [f"HA={k}  ({v:,})" for k, v in counts.items()],
                      loc="lower center", bbox_to_anchor=(0.5,-0.08),
                      framealpha=0.1, edgecolor=C["surface1"],
                      ncol=2, fontsize=9, labelcolor=C["text"])
            ax.set_title("Répartition Heart Attack", fontsize=13,
                         fontweight="bold", color=C["text"], pad=14)

        elif gtype == "box_age":
            groups= [("No", PALETTE["No"]), ("Yes", PALETTE["Yes"])]
            data = [df[df["Heart_Attack"]==v]["Age"].dropna().values for v,_ in groups]
            bp = ax.boxplot(data, patch_artist=True, notch=True, widths=0.45,medianprops=dict(color="white", lw=2.5),whiskerprops=dict(color=C["surface2"], lw=1.4),
                            capprops=dict(color=C["surface2"], lw=1.8),flierprops=dict(marker="o", markersize=3,markerfacecolor=C["surface2"], alpha=0.4))
            for patch, (_, col) in zip(bp["boxes"], groups):
                patch.set_facecolor(col); patch.set_alpha(0.7)
            for i, (vals, (v, col)) in enumerate(zip(data, groups)):
                jitter = np.random.uniform(-0.18, 0.18, min(400, len(vals)))
                sample = vals[np.random.choice(len(vals), min(400, len(vals)), replace=False)]
                ax.scatter(np.full(len(sample), i+1) + jitter, sample,
                           alpha=0.18, s=9, color=col, zorder=2)
                med = np.median(vals)
                ax.text(i+1, med + 1.5, f"  Méd.={med:.0f}", color="white",
                        fontsize=8.5, va="bottom", ha="center", fontweight="bold")
            ax.set_xticks([1,2]); ax.set_xticklabels(["Non","Oui"], fontsize=10)
            self._style(ax, "Distribution de l'âge selon le statut Heart Attack",
                        "Heart Attack", "Âge")

        elif gtype == "heatmap":
            dfc = df.select_dtypes(include=["number"]).copy()
            for c in df.select_dtypes("object").columns:
                try: dfc[c] = LabelEncoder().fit_transform(df[c].astype(str))
                except: pass
            dfc.drop(columns=["HA_Binary"], errors="ignore", inplace=True)
            corr= dfc.corr()
            mask= np.triu(np.ones_like(corr, dtype=bool))
            annot = corr.copy().map(lambda v: f"{v:.2f}" if abs(v) >= 0.4 else "")
            sns.heatmap(corr, mask=mask, ax=ax, cmap="RdBu_r", center=0,
                        vmin=-1, vmax=1, linewidths=0.4, linecolor=C["surface0"],
                        annot=annot, fmt="", annot_kws={"size":7, "color":C["text"]},
                        cbar_kws={"shrink":0.65, "pad":0.02})
            ax.set_title("Heatmap de corrélation (triangle inférieur, |r|≥0.4 annoté)",fontsize=12, fontweight="bold", color=C["text"], pad=12)
            ax.tick_params(axis="x", rotation=45, labelsize=8)
            ax.tick_params(axis="y", rotation=0,  labelsize=8)
            ax.collections[0].colorbar.ax.tick_params(labelsize=8, colors=C["subtext"])

        elif gtype == "scatter_age_bp":
            sample = df.sample(min(8000, len(df)), random_state=42)
            hb = ax.hexbin(sample["Age"], sample["Blood_Pressure"],
                           gridsize=40, cmap="YlOrRd", mincnt=1,linewidths=0.2, alpha=0.85)
            cb = self.canvas.fig.colorbar(hb, ax=ax, pad=0.01)
            cb.ax.tick_params(labelsize=8, colors=C["subtext"])
            cb.set_label("Densité", color=C["subtext"], fontsize=9)
            ax.axhline(140, color=C["red"],    lw=1.4, ls="--", alpha=0.8, label="HTA St.2 (140)")
            ax.axhline(130, color=C["yellow"], lw=1.2, ls=":",  alpha=0.7, label="HTA St.1 (130)")
            ax.axvline(55,  color=C["mauve"],  lw=1.2, ls=":",  alpha=0.7, label="Âge ≥55")
            self._style(ax, "Densité : Âge vs Pression artérielle", "Âge (ans)",
                        "Pression artérielle (mmHg)", grid=False)
            leg = ax.legend(fontsize=8, framealpha=0.15, edgecolor=C["surface1"])
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "scatter_clin_age":
            sample = df.sample(min(5000, len(df)), random_state=42)
            sc = ax.scatter(sample["Age"], sample["Clinical_Score"],c=sample["HA_Binary"], cmap="RdBu_r",
                            alpha=0.55, s=16, edgecolors="none",vmin=0, vmax=1)
            cb = self.canvas.fig.colorbar(sc, ax=ax, pad=0.01)
            cb.set_label("Heart Attack (0=Non / 1=Oui)", color=C["subtext"], fontsize=9)
            cb.ax.tick_params(labelsize=8, colors=C["subtext"])
            thr = df["Clinical_Score"].quantile(0.84)
            ax.axhline(thr, color=C["red"], lw=1.5, ls="--", alpha=0.8,
                       label=f"Seuil 84e pct = {thr:.0f}")
            self._style(ax, "Score clinique ACC/AHA vs Âge",
                        "Âge (ans)", "Score clinique")
            leg = ax.legend(fontsize=9, framealpha=0.12, edgecolor=C["surface1"])
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "violin_clin":
            order_all = ["<30","30-39","40-49","50-59","60-69","70-79","80+"]
            df2 = df.copy(); df2["Age_Group"] = df2["Age_Group"].astype(str)
            order_ex = [o for o in order_all if o in df2["Age_Group"].unique()]
            if not order_ex:
                ax.text(0.5,0.5,"Pas assez de données",ha="center",va="center",transform=ax.transAxes, color=C["subtext"]); return
            sns.violinplot(data=df2, x="Age_Group", y="Clinical_Score",
                           hue="Heart_Attack", order=order_ex,
                           palette={"No": C["blue"], "Yes": C["red"]},
                           ax=ax, inner="quartile", linewidth=1.2, alpha=0.82,
                           legend=True)
            ax.axhline(df2["Clinical_Score"].quantile(0.84), color=C["yellow"],lw=1.4, ls="--", alpha=0.8, label="Seuil 84e pct")
            self._style(ax, "Score clinique ACC/AHA par tranche d'âge",
                        "Tranche d'âge", "Score clinique")
            ax.tick_params(axis="x", rotation=15)
            leg = ax.get_legend()
            if leg:
                leg.set_frame_on(True)
                leg.get_frame().set_facecolor(C["surface0"])
                leg.get_frame().set_edgecolor(C["surface1"])
                for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "kde_bp":
            from scipy.stats import gaussian_kde
            bp_min = df["Blood_Pressure"].min(); bp_max = df["Blood_Pressure"].max()
            xs = np.linspace(bp_min, bp_max, 500)
            for ha, grp in df.groupby("Heart_Attack"):
                col  = PALETTE.get(ha, "#aaa")
                vals = grp["Blood_Pressure"].dropna().values
                if len(vals) < 5: continue
                kde = gaussian_kde(vals, bw_method=0.25)
                ys  = kde(xs)
                ax.plot(xs, ys, color=col, lw=2.4, label=f"HA={ha}")
                ax.fill_between(xs, ys, alpha=0.18, color=col)
            for x, lbl, col in [(120,C["green"],"Normal"),(130,C["yellow"],"Élevée"),
                                  (140,C["red"],"HTA St.2")]:
                ax.axvline(x, lw=1.2, ls=":", color=col, alpha=0.7)
                ax.text(x+0.5, ax.get_ylim()[1]*0.97, lbl,color=col, fontsize=7.5, va="top")
            self._style(ax, "Distribution de la pression artérielle (KDE lissée)","Pression artérielle (mmHg)", "Densité de probabilité")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"], fontsize=9)
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "box_cvd":
            regions = sorted(df["Region"].dropna().unique())
            if not regions: return
            region_colors = [C["blue"],C["green"],C["yellow"],C["mauve"],C["peach"]]
            data_r = [df[df["Region"]==r]["CVD_Risk_Score"].dropna().values for r in regions]
            bp2 = ax.boxplot(data_r, patch_artist=True, notch=True, widths=0.5,
                             medianprops=dict(color="white", lw=2),
                             whiskerprops=dict(color=C["surface2"], lw=1.3),
                             capprops=dict(color=C["surface2"], lw=1.5),
                             flierprops=dict(marker=".", markersize=3,
                                             markerfacecolor=C["surface2"], alpha=0.3))
            for patch, col in zip(bp2["boxes"], region_colors):
                patch.set_facecolor(col); patch.set_alpha(0.72)
            ax.set_xticklabels(regions, fontsize=9)
            self._style(ax, "Score de risque CVD par Région (boxplot encochée)","Région", "CVD Risk Score")

        elif gtype == "count_region":
            regions = sorted(df["Region"].dropna().unique())
            no_ct  = df[df["Heart_Attack"]=="No"]["Region"].value_counts().reindex(regions, fill_value=0)
            yes_ct = df[df["Heart_Attack"]=="Yes"]["Region"].value_counts().reindex(regions, fill_value=0)
            x = np.arange(len(regions))
            w = 0.38
            b1 = ax.bar(x - w/2, no_ct.values,  w, label="HA=Non",
                        color=PALETTE["No"],  alpha=0.82, edgecolor=C["base"], linewidth=0.5)
            b2 = ax.bar(x + w/2, yes_ct.values, w, label="HA=Oui",color=PALETTE["Yes"], alpha=0.82, edgecolor=C["base"], linewidth=0.5)
            ax.set_xticks(x); ax.set_xticklabels(regions, fontsize=9)
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    if h > 0:
                        ax.text(bar.get_x()+bar.get_width()/2, h+50,
                                f"{h:,}", ha="center", va="bottom",
                                fontsize=7, color=C["subtext"])
            self._style(ax, "Effectifs par Région et statut Heart Attack","Région", "Effectif")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"], fontsize=9)
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype == "bar_multi":
            var_lbl = self.bar_var_combo.currentText()
            col= BAR_MULTI_VARS.get(var_lbl, "Region")
            df2= df.copy(); df2[col] = df2[col].astype(str)
            if "HA_Binary" not in df2.columns:
                ax.text(0.5,0.5,"Colonne HA_Binary manquante", ha="center", va="center",transform=ax.transAxes, color=C["red"], fontsize=12); return
            taux = (df2.groupby(col)["HA_Binary"].mean() * 100).sort_values(ascending=False)
            counts= df2.groupby(col).size().reindex(taux.index)
            if taux.empty:
                ax.text(0.5,0.5,"Pas assez de données", ha="center", va="center",
                        transform=ax.transAxes, color=C["subtext"], fontsize=12); return
            mean_all  = df2["HA_Binary"].mean() * 100
            bar_cols  = self._bar_colors(taux.values)
            bars = ax.barh(range(len(taux)), taux.values, color=bar_cols, height=0.62)
            ax.set_yticks(range(len(taux)))
            ax.set_yticklabels([str(v) for v in taux.index],fontsize=9, color=C["text"])
            ax.invert_yaxis()
            ax.axvline(mean_all, color=C["yellow"], lw=1.6, ls="--",
                       label=f"Moy. {mean_all:.1f}%", zorder=5)
            for i, (bar, v, n) in enumerate(zip(bars, taux.values, counts.values)):
                ax.text(v + 0.4, i, f"{v:.1f}%  (n={n:,})",
                        va="center", fontsize=8, color=C["text"])
            ax.set_xlim(0, max(taux.values) * 1.28)
            self._style(ax, f"Taux d'infarctus (%) par {var_lbl}", "Taux (%)", "")
            leg = ax.legend(framealpha=0.15, edgecolor=C["surface1"], fontsize=9)
            for t in leg.get_texts(): t.set_color(C["text"])

        elif gtype in BAR_MAP:
            col= BAR_MAP[gtype]
            df2 = df.copy(); df2[col] = df2[col].astype(str)
            taux =(df2.groupby(col)["HA_Binary"].mean() * 100).sort_values(ascending=False)
            if taux.empty:
                ax.text(0.5,0.5,"Pas assez de données", ha="center", va="center",
                        transform=ax.transAxes, color=C["subtext"], fontsize=12); return
            mean_all=df2["HA_Binary"].mean() * 100
            bar_cols =self._bar_colors(taux.values)
            y_pos= np.arange(len(taux))
            bars = ax.barh(y_pos, taux.values, height=0.6, color=bar_cols,
                            edgecolor=C["base"], linewidth=0.5)
            for i, (bar, val, cat) in enumerate(zip(bars, taux.values, taux.index)):
                n_cat = df2[df2[col]==str(cat)].shape[0]
                ax.text(val + 0.25, bar.get_y()+bar.get_height()/2,
                        f" {val:.1f}%  (n={n_cat:,})",
                        va="center", fontsize=8.5, color=C["text"])
                if val > mean_all:
                    ax.barh(i, taux.values.max()*1.42, height=0.6,
                            left=0, color=C["red"], alpha=0.04)
            ax.axvline(mean_all, color=C["yellow"], lw=1.6, ls="--", alpha=0.85,
                       label=f"Moy. globale = {mean_all:.1f}%")
            ax.set_yticks(y_pos); ax.set_yticklabels(taux.index, fontsize=9)
            ax.set_xlim(0, taux.values.max() * 1.52)
            col_clean = col.replace("_"," ").title()
            self._style(ax, f"Taux de Heart Attack par {col_clean}","Taux HA (%)", col_clean, grid=False)
            ax.xaxis.grid(True, color=C["surface1"], alpha=0.45,linestyle="--", linewidth=0.7)
            ax.set_axisbelow(True)
            leg = ax.legend(fontsize=9, framealpha=0.15, edgecolor=C["surface1"],
                            loc="lower right")
            for t in leg.get_texts(): t.set_color(C["text"])

PATIENT_PARAMS = [
    ("Âge",                  "Age",                   "spin",  18,90,55),
    ("Pression artérielle",  "Blood_Pressure",        "spin",  90,180,130),
    ("Score CVD brut",       "CVD_Risk_Score",        "spin",  10,99,50),
    ("Sexe",                 "Gender",                "combo", ["Male","Female"],"Male"),
    ("Tabagisme",           "Smoking_Status",        "combo", ["Non-Smoker","Smoker"],"Non-Smoker"),
    ("Hypertension",         "Hypertension",          "combo", ["No","Yes"],"No"),
    ("Diabète",              "Diabetes",              "combo", ["No","Yes"],"No"),
    ("Obésité",              "Obesity",               "combo", ["No","Yes"],"No"),
    ("Cholestérol",          "Cholesterol_Level",     "combo", ["Low","Normal","High"],"Normal"),
    ("Pollution air",        "Air_Pollution_Exposure","combo", ["Low","Medium","High"],"Low"),
    ("Activité physique",    "Physical_Activity",     "combo", ["Low","Medium","High"],"Medium"),
    ("Alimentation",         "Diet_Score",            "combo", ["Poor","Moderate","Healthy"],"Moderate"),
    ("Stress",               "Stress_Level",          "combo", ["Low","Medium","High"],"Low"),
    ("Alcool",               "Alcohol_Consumption",   "combo", ["No","Yes"],"No"),
    ("ATCD familiaux",       "Family_History_CVD",    "combo", ["No","Yes"],"No"),
    ("Accès aux soins",      "Healthcare_Access",     "combo", ["Poor","Moderate","Good"],"Moderate"),
    ("Rural / Urbain",       "Rural_or_Urban",        "combo", ["Rural","Urban"],"Urban"),
    ("Région",               "Region",               "combo", ["Central","Eastern","Northern","Southern","Western"],"Eastern"),
    ("Hôpital dispo.",       "Hospital_Availability", "combo", ["Low","Medium","High"],"Medium"),
    ("MTC (méd. trad.)",     "TCM_Use",               "combo", ["No","Yes"],"No"),
    ("Emploi",               "Employment_Status",     "combo", ["Employed","Retired","Unemployed"],"Employed"),
    ("Éducation",            "Education_Level",       "combo", ["Primary","Secondary","Higher"],"Secondary"),
    ("Revenu",               "Income_Level",          "combo", ["Low","Middle","High"],"Middle"),
    ("Maladie rénale",       "Chronic_Kidney_Disease","combo", ["No","Yes"],"No"),
    ("ATCD crise cardiaque", "Previous_Heart_Attack","combo", ["No","Yes"],"No"),
]

SIMU_SLIDES = [
    ("Risque",     "Jauge de risque cardiaque",              "gauge"),
    ("Variables",  "Top 20 — Importance globale (RF)",       "global_imp"),
    ("Patient",   "Contribution des variables/ce patient",   "contrib"),
    ("Modèle",     "Matrice de confusion",                   "cm"),
    ("Modèle",     "RF vs Rég. Logistique — Métriques",      "perf"),
]

# page de simulaton ML - predict risque cardiaue
class PageSimulation(QWidget):
    def __init__(self):
        super().__init__()
        self._clinical_score = 0
        self.params: dict ={}
        self._slide_idx = 0
        self._last_proba= None
        self._last_vec = None
        self._build()

    def _build(self):
        root = QHBoxLayout(self); root.setContentsMargins(0,0,0,0); root.setSpacing(0)

        left_w = QWidget(); left_w.setFixedWidth(280)
        left_w.setStyleSheet(f"background:{C['mantle']}; border-right:1px solid {C['surface1']}; QPushButton#accent{{background:{C['blue']};color:{C['base']};font-weight:bold;border:none;border-radius:6px;padding:8px 18px;}} QPushButton#success{{background:{C['green']};color:{C['base']};font-weight:bold;border:none;border-radius:6px;}}")
        left_l = QVBoxLayout(left_w); left_l.setContentsMargins(10,14,10,14); left_l.setSpacing(6)
        left_l.addWidget(QLabel("<b>PROFIL PATIENT</b>",styleSheet=f"color:{C['blue']};font-size:13px;"))
        left_l.addWidget(sep())

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Modèle :", styleSheet=f"color:{C['subtext']};"))
        self.model_selector = QComboBox()
        self.model_selector.addItems(["Random Forest", "Régression Logistique"])
        self.model_selector.setFixedHeight(28)
        model_row.addWidget(self.model_selector, 1)
        left_l.addLayout(model_row)

        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border:none; background:transparent;")
        inner= QWidget(); inner.setStyleSheet("background:transparent;")
        form = QFormLayout(inner); form.setSpacing(5); form.setContentsMargins(4,4,4,4)
        form.setLabelAlignment(Qt.AlignRight)
        for entry in PATIENT_PARAMS:
            label, key, kind = entry[0], entry[1], entry[2]
            lbl = QLabel(label); lbl.setStyleSheet(f"color:{C['subtext']}; font-size:11px;")
            if kind == "spin":
                lo, hi, default = entry[3], entry[4], entry[5]
                w = QSpinBox(); w.setRange(lo, hi); w.setValue(default); w.setFixedHeight(26)
            else:
                choices, default = entry[3], entry[4]
                w = QComboBox(); w.addItems(choices); w.setCurrentText(default); w.setFixedHeight(26)
            self.params[key] = w
            form.addRow(lbl, w)
        scroll.setWidget(inner)
        left_l.addWidget(scroll, 1)
        left_l.addWidget(sep())

        self.train_progress = QProgressBar(); self.train_progress.setRange(0,0)
        self.train_progress.setVisible(False)
        left_l.addWidget(self.train_progress)
        self.btn_train = btn("  Entraîner les modèles  ", "accent")
        self.btn_train.setStyleSheet(f"QPushButton{{background:{C['blue']};color:{C['base']};font-weight:bold;border:none;border-radius:6px;padding:8px 18px;}} QPushButton:hover{{background:{C['lavender']};color:{C['base']};}}")
        self.btn_train.clicked.connect(self._train_models)
        self.btn_predict = btn("  Prédire le risque  ", "accent")
        self.btn_predict.setStyleSheet(f"QPushButton{{background:{C['blue']};color:{C['base']};font-weight:bold;border:none;border-radius:6px;padding:8px 18px;}} QPushButton:hover{{background:{C['lavender']};color:{C['base']};}} QPushButton:disabled{{background:{C['surface1']};color:{C['subtext']};}}")
        self.btn_predict.clicked.connect(self._predict)
        self.btn_predict.setEnabled(False)
        left_l.addWidget(self.btn_train); left_l.addWidget(self.btn_predict)
        self.lbl_train_status = QLabel("Modèles non entraînés")
        self.lbl_train_status.setStyleSheet(f"color:{C['yellow']};font-size:11px;")
        self.lbl_train_status.setAlignment(Qt.AlignCenter)
        left_l.addWidget(self.lbl_train_status)
        root.addWidget(left_w)

        right_w= QWidget()
        right_l =QVBoxLayout(right_w)
        right_l.setContentsMargins(12, 8, 12, 4); right_l.setSpacing(5)

        hr = QHBoxLayout(); hr.setSpacing(10)
        self.lbl_slide_cat = QLabel("")
        self.lbl_slide_cat.setFixedHeight(22)
        self.lbl_slide_cat.setStyleSheet(
            f"color:{C['base']};background:{C['mauve']};border-radius:5px;"
            f"font-size:10px;font-weight:bold;padding:0 10px;")
        hr.addWidget(self.lbl_slide_cat)
        self.lbl_slide_title = QLabel("—")
        self.lbl_slide_title.setStyleSheet(
            f"color:{C['text']};font-size:14px;font-weight:bold;")
        hr.addWidget(self.lbl_slide_title, 1)
        self.lbl_result_badge = QLabel("")
        self.lbl_result_badge.setFixedHeight(26)
        self.lbl_result_badge.setStyleSheet(
            f"color:{C['base']};background:{C['green']};border-radius:6px;"
            f"font-size:11px;font-weight:bold;padding:0 14px;")
        self.lbl_result_badge.setVisible(False)
        hr.addWidget(self.lbl_result_badge)
        right_l.addLayout(hr)

        self.cv_main = MplCanvas(w=10, h=6)
        self.toolbar = NavigationToolbar2QT(self.cv_main, self)
        self.toolbar.setStyleSheet(f"background:{C['mantle']};color:{C['text']};border:none;")
        right_l.addWidget(self.toolbar)
        right_l.addWidget(self.cv_main, 1)

        nav_bar = QWidget(); nav_bar.setFixedHeight(56)
        nav_bar.setStyleSheet(
            f"background:{C['mantle']};border-top:1px solid {C['surface1']};")
        nav = QHBoxLayout(nav_bar)
        nav.setContentsMargins(14, 8, 14, 8); nav.setSpacing(14)
        _ss = (f"QPushButton{{background:{C['surface0']};color:{C['mauve']};"
               f"border:none;border-radius:8px;font-size:18px;font-weight:bold;}}"
               f"QPushButton:hover{{background:{C['mauve']};color:{C['base']};}}"
               f"QPushButton:pressed{{background:{C['lavender']};}}")
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedSize(48, 38); self.btn_prev.setCursor(Qt.PointingHandCursor)
        self.btn_prev.setStyleSheet(_ss); self.btn_prev.clicked.connect(self._prev_slide)
        nav.addWidget(self.btn_prev); nav.addStretch(1)
        self.nav_dots = QLabel("")
        self.nav_dots.setAlignment(Qt.AlignCenter)
        self.nav_dots.setStyleSheet(f"color:{C['mauve']};font-size:13px;letter-spacing:3px;")
        nav.addWidget(self.nav_dots)
        self.nav_idx_lbl = QLabel("")
        self.nav_idx_lbl.setAlignment(Qt.AlignCenter)
        self.nav_idx_lbl.setStyleSheet(
            f"color:{C['subtext']};font-size:11px;min-width:40px;")
        nav.addWidget(self.nav_idx_lbl); nav.addStretch(1)
        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedSize(48, 38); self.btn_next.setCursor(Qt.PointingHandCursor)
        self.btn_next.setStyleSheet(_ss); self.btn_next.clicked.connect(self._next_slide)
        nav.addWidget(self.btn_next)
        right_l.addWidget(nav_bar)

        self.lbl_slide_status = QLabel("")
        self.lbl_slide_status.setStyleSheet(
            f"color:{C['subtext']};font-size:10px;padding:1px 4px;")
        right_l.addWidget(self.lbl_slide_status)
        root.addWidget(right_w, 1)

        self._update_slide_ui()
        self._refresh_current_slide()

    def _prev_slide(self):
        self._slide_idx = (self._slide_idx - 1) % len(SIMU_SLIDES)
        self._update_slide_ui(); self._refresh_current_slide()

    def _next_slide(self):
        self._slide_idx = (self._slide_idx + 1) % len(SIMU_SLIDES)
        self._update_slide_ui(); self._refresh_current_slide()

    def _update_slide_ui(self):
        cat, title, _ = SIMU_SLIDES[self._slide_idx]
        n = len(SIMU_SLIDES); i = self._slide_idx
        self.lbl_slide_cat.setText(f"  {cat}  ")
        self.lbl_slide_title.setText(title)
        self.nav_dots.setText("".join("●" if j == i else "○" for j in range(n)))
        self.nav_idx_lbl.setText(f"{i+1} / {n}")

    def _refresh_current_slide(self):
        _, _, stype = SIMU_SLIDES[self._slide_idx]
        if stype == "gauge":
            if self._last_proba is not None:
                self._draw_gauge(self._last_proba)
            else:
                self._draw_gauge_empty()
        elif stype == "global_imp":
            if AD.importances is not None:
                self._draw_global_importance()
            else:
                self._draw_empty_chart("Entraîner les modèles d'abord")
        elif stype == "contrib":
            if self._last_vec is not None:
                self._draw_feature_contrib(self._last_vec)
            else:
                self._draw_empty_chart("Faites une prédiction d'abord")
        elif stype == "cm":
            use_lr = self.model_selector.currentIndex() == 1
            res = AD.results_lr if use_lr else AD.results_rf
            if res:
                self._draw_cm(res, self._last_proba)
            else:
                self._draw_empty_chart("Entraîner les modèles d'abord")
        elif stype == "perf":
            if AD.results_rf:
                self._draw_perf_table()
            else:
                self._draw_empty_chart("Entraîner les modèles d'abord")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Left: self._prev_slide()
        elif event.key() == Qt.Key_Right: self._next_slide()
        else: super().keyPressEvent(event)

    def _draw_empty_chart(self, text=""):
        self.cv_main.fig.clear()
        ax = self.cv_main.fig.add_subplot(111); ax.axis("off")
        ax.set_facecolor(C["base"])
        ax.text(0.5, 0.5, text, ha="center", va="center",
                transform=ax.transAxes, color=C["subtext"], fontsize=13,
                style="italic")
        self.cv_main.draw()

    def _train_models(self):
        if AD.df_working is None:
            QMessageBox.warning(self, "Attention", "Charger un fichier CSV d'abord."); return
        self.btn_train.setEnabled(False)
        self.train_progress.setVisible(True)
        self.lbl_train_status.setText("Entraînement en cours…")
        self.lbl_train_status.setStyleSheet(f"color:{C['yellow']};font-size:11px;")
        self._thread = TrainThread(AD.df_working)
        self._thread.progress.connect(self.lbl_train_status.setText)
        self._thread.finished.connect(self._on_train_done)
        self._thread.error.connect(self._on_train_error)
        self._thread.start()

    def _on_train_done(self, result):
        AD.model_rf    = result["rf"]
        AD.model_lr   =  result["lr"]
        AD.scaler      = result["scaler"]
        AD.results_rf  = result["results_rf"]
        AD.results_lr  = result["results_lr"]
        AD.importances = result["importances"]
        AD.features   =  result["features"]
        self.train_progress.setVisible(False)
        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(True)
        self.lbl_train_status.setText("Modèles prêts ✓")
        self.lbl_train_status.setStyleSheet(
            f"color:{C['green']};font-size:11px;font-weight:bold;")
        self._slide_idx = 1
        self._update_slide_ui(); self._refresh_current_slide()

    def _on_train_error(self, msg):
        self.train_progress.setVisible(False)
        self.btn_train.setEnabled(True)
        self.lbl_train_status.setText(f"Erreur : {msg}")
        self.lbl_train_status.setStyleSheet(f"color:{C['red']};font-size:11px;")

    def _build_vector(self) -> pd.DataFrame:
        p = {k: (w.value() if isinstance(w, QSpinBox) else w.currentText())
             for k, w in self.params.items()}
        self._clinical_score = compute_clinical_score(p)
        row = {"Age": int(p["Age"]), "Blood_Pressure": int(p["Blood_Pressure"]),
               "CVD_Risk_Score": int(p["CVD_Risk_Score"])}
        for col, mapping in ORDINAL_MAPS.items():
            row[col] = mapping.get(p.get(col, ""), 0)
        for col in BINARY_YES_NO:
            row[col] = 1 if p.get(col, "No") == "Yes" else 0
        for orig_col, rules in OH_RULES.items():
            val = p.get(orig_col, rules["drop"])
            for cat, feat_name in rules["cols"].items():
                row[feat_name] = 1 if val == cat else 0
        return pd.DataFrame([{fn: row.get(fn, 0) for fn in AD.features}])

    def _predict(self):
        try:
            if AD.model_rf is None:
                QMessageBox.warning(self, "Attention", "Entraîner les modèles d'abord."); return
            use_lr= self.model_selector.currentIndex() == 1
            model= AD.model_lr if use_lr else AD.model_rf
            res   = AD.results_lr if use_lr else AD.results_rf
            model_name = "Rég. Logistique" if use_lr else "Random Forest"
            vec = self._build_vector()
            vec_s = AD.scaler.transform(vec)
            proba = model.predict_proba(vec_s)[0, 1]
            self._last_proba = proba
            self._last_vec   = vec
            if proba >= 0.6:
                level, color = "RISQUE ÉLEVÉ",  C["red"]
            elif proba >= 0.35:
                level, color = "RISQUE MODÉRÉ", C["yellow"]
            else:
                level, color = "RISQUE FAIBLE", C["green"]
            self.lbl_result_badge.setText(
                f"  {level}  {proba*100:.1f}%  ·  Score ACC/AHA {self._clinical_score}  [{model_name}]  ")
            self.lbl_result_badge.setStyleSheet(
                f"color:{C['base']};background:{color};border-radius:6px;"
                f"font-size:11px;font-weight:bold;padding:0 14px;")
            self.lbl_result_badge.setVisible(True)
            self._slide_idx = 0
            self._update_slide_ui(); self._refresh_current_slide()
        except Exception as e:
            QMessageBox.critical(self, "Erreur prédiction", str(e))

    def _draw_gauge(self, proba):
        self.cv_main.fig.clear()
        ax = self.cv_main.fig.add_subplot(111, aspect="equal")
        ax.set_facecolor(C["base"])
        ax.set_xlim(-1.55, 1.55); ax.set_ylim(-0.55, 1.6); ax.axis("off")
        ax.add_patch(Wedge((0,0), 1.26, 0, 180, width=0.50,facecolor=C["mantle"], alpha=0.6, zorder=0))
        sector_data = [
            (C["green"],  180, 120, "Faible"),
            (C["yellow"], 120,  60, "Modéré"),
            (C["red"],     60,   0, "Élevé"),
        ]
        for color, a0, a1, _ in sector_data:
            ax.add_patch(Wedge((0,0), 1.19, a1, a0, width=0.05,
                               facecolor=color, alpha=0.9, zorder=2))
            ax.add_patch(Wedge((0,0), 1.13, a1, a0, width=0.30,
                               facecolor=color, alpha=0.75, zorder=1))
        for deg, lbl in [(180,"0%"), (90,"50%"), (0,"100%")]:
            r = np.radians(deg)
            ax.text(1.35*np.cos(r), 1.35*np.sin(r), lbl,
                    ha="center", va="center", fontsize=9, color=C["subtext"])
        angle= 180 - proba * 180
        rad = np.radians(angle)
        needle_x= 0.95 * np.cos(rad)
        needle_y = 0.95 * np.sin(rad)
        ax.annotate("", xy=(needle_x*0.98, needle_y*0.98), xytext=(0,0),
                    arrowprops=dict(arrowstyle="-|>", color=C["surface0"],
                                   lw=4.5, mutation_scale=18), zorder=3)
        ax.annotate("", xy=(needle_x, needle_y), xytext=(0,0),
                    arrowprops=dict(arrowstyle="-|>", color="white",
                                   lw=2.8, mutation_scale=18), zorder=4)
        ax.add_patch(Circle((0,0), 0.085, color=C["text"], zorder=5))
        ax.add_patch(Circle((0,0), 0.055, color=C["mantle"], zorder=6))
        pct = proba * 100
        col = C["red"] if pct >= 60 else (C["yellow"] if pct >= 35 else C["green"])
        ax.text(0, -0.18, f"{pct:.1f}%", ha="center", fontsize=28,fontweight="bold", color=col, zorder=7)
        level = "RISQUE ÉLEVÉ" if pct>=60 else ("RISQUE MODÉRÉ" if pct>=35 else "RISQUE FAIBLE")
        ax.text(0, -0.36, level, ha="center", fontsize=10,
                fontweight="bold", color=col, alpha=0.9)
        for _, a0, a1, lbl in sector_data:
            mid_rad = np.radians((a0+a1)/2)
            ax.text(1.02*np.cos(mid_rad)*1.3, 1.02*np.sin(mid_rad)*1.3,
                    lbl, ha="center", va="center", fontsize=9,
                    color=C["subtext"], style="italic")
        ax.set_title("Probabilité de risque cardiaque",fontsize=12, color=C["subtext"], pad=4)
        self.cv_main.fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
        self.cv_main.draw()

    def _draw_gauge_empty(self):
        self.cv_main.fig.clear()
        ax = self.cv_main.fig.add_subplot(111, aspect="equal")
        ax.set_facecolor(C["base"])
        ax.set_xlim(-1.55,1.55); ax.set_ylim(-0.55,1.6); ax.axis("off")
        ax.add_patch(Wedge((0,0),1.26,0,180, width=0.50, facecolor=C["mantle"], alpha=0.4))
        for color, a0, a1 in [(C["green"],180,120),(C["yellow"],120,60),(C["red"],60,0)]:
            ax.add_patch(Wedge((0,0),1.13,a1,a0, width=0.30, facecolor=color, alpha=0.22))
        ax.add_patch(Circle((0,0),0.085, color=C["surface2"], zorder=5))
        ax.text(0, 0.45, "Compléter le profil\net cliquer Prédire", ha="center", va="center",
                color=C["subtext"], fontsize=12, style="italic")
        ax.set_title("Probabilité de risque cardiaque",
                     fontsize=12, color=C["text"], pad=4)
        self.cv_main.fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
        self.cv_main.draw()

    def _draw_global_importance(self):
        if AD.importances is None: return
        self.cv_main.fig.clear()
        ax  = self.cv_main.fig.add_subplot(111)
        ax.set_facecolor(C["base"])
        top = AD.importances.head(20)
        labels = (top.index
                  .str.replace("_", " ").str.replace("Status","")
                  .str.replace("Level","").str.strip())
        colors = plt.cm.cool(np.linspace(0.15, 0.85, len(top)))[::-1]
        y_pos=np.arange(len(top))
        bars= ax.barh(y_pos, top.values, height=0.65,
                         color=colors, edgecolor=C["base"], linewidth=0.4)
        for i in range(0, len(top), 2):
            ax.axhspan(i-0.4, i+0.4, color=C["surface0"], alpha=0.25, zorder=0)
        for bar, val, lbl in zip(bars, top.values, labels):
            ax.text(val + 0.0005, bar.get_y()+bar.get_height()/2,
                    f" {val:.4f}", va="center", fontsize=9, color=C["text"])
        ax.set_yticks(y_pos); ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Importance (Gini)", fontsize=10, color=C["subtext"])
        ax.set_title("Top 20 variables — importance globale · Random Forest",fontsize=13, fontweight="bold", color=C["text"], pad=12)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C["surface1"]); ax.spines["bottom"].set_color(C["surface1"])
        ax.tick_params(colors=C["subtext"], labelsize=9)
        ax.xaxis.grid(True, color=C["surface1"], alpha=0.4, linewidth=0.7)
        ax.set_axisbelow(True)
        self.cv_main.fig.subplots_adjust(left=0.22, right=0.97, bottom=0.08, top=0.93)
        self.cv_main.draw()

    def _draw_feature_contrib(self, vec):
        self.cv_main.fig.clear()
        ax = self.cv_main.fig.add_subplot(111)
        ax.set_facecolor(C["base"])
        if AD.importances is None: self.cv_main.draw(); return
        top    = AD.importances.head(16)
        common = [f for f in top.index if f in vec.columns]
        if not common: self.cv_main.draw(); return
        contrib= vec[common].values[0] * top.loc[common].values
        cs = pd.Series(contrib, index=common).sort_values()
        labels= cs.index.str.replace("_"," ").str.strip()
        y_pos = np.arange(len(cs))
        max_abs = max(abs(cs.values).max(), 1e-9)
        colors  = []
        for v in cs.values:
            intensity = abs(v) / max_abs
            if v > 0:
                colors.append(plt.cm.Reds(0.35 + 0.55 * intensity))
            else:
                colors.append(plt.cm.Greens(0.35 + 0.55 * intensity))
        bars =ax.barh(y_pos, cs.values, height=0.65,
                       color=colors, edgecolor=C["base"], linewidth=0.4)
        ax.axvline(0, color=C["text"], lw=1.1, alpha=0.45, zorder=3)
        for bar, val in zip(bars, cs.values):
            xpos = val + (max_abs*0.04 if val >= 0 else -max_abs*0.04)
            ha   = "left" if val >= 0 else "right"
            ax.text(xpos, bar.get_y()+bar.get_height()/2,
                    f"{val:+.4f}", va="center", ha=ha,
                    fontsize=8.5, color=C["text"])
        ax.set_yticks(y_pos); ax.set_yticklabels(labels, fontsize=9.5)
        ax.set_title("Contribution des variables pour ce patient",fontsize=13, fontweight="bold", color=C["text"], pad=12)
        ax.set_xlabel("Importance × valeur encodée  (rouge = risque ↑ / vert = risque ↓)",fontsize=9.5, color=C["subtext"])
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C["surface1"]); ax.spines["bottom"].set_color(C["surface1"])
        ax.tick_params(colors=C["subtext"])
        ax.xaxis.grid(True, color=C["surface1"], alpha=0.4, linewidth=0.6)
        ax.set_axisbelow(True)
        self.cv_main.fig.subplots_adjust(left=0.22, right=0.95, bottom=0.10, top=0.93)
        self.cv_main.draw()

    def _draw_cm(self, res, proba=None):
        self.cv_main.fig.clear()
        ax = self.cv_main.fig.add_subplot(111)
        ax.set_facecolor(C["base"])
        cm    = res["cm"]
        total = cm.sum()
        annot = np.array([[f"{v}\n({v/total*100:.1f}%)" for v in row] for row in cm])
        from matplotlib.colors import LinearSegmentedColormap
        cmap_cm = LinearSegmentedColormap.from_list(
            "cm_custom", [C["mantle"], C["blue"]], N=256)
        sns.heatmap(cm, annot=annot, fmt="", ax=ax,
                    cmap=cmap_cm, cbar=False,
                    xticklabels=["Prédit : Non", "Prédit : Oui"],
                    yticklabels=["Réel : Non", "Réel : Oui"],
                    linewidths=2, linecolor=C["base"],
                    annot_kws={"size": 13, "weight": "bold", "color": C["text"]})
        for (r, c_), color in [((0,0),C["green"]),((1,1),C["green"]),
                                ((0,1),C["red"]),  ((1,0),C["red"])]:
            ax.add_patch(plt.Rectangle((c_,r), 1, 1, fill=False,
                                       edgecolor=color, lw=2.5, zorder=4))
        ax.set_title("Matrice de confusion", fontsize=14,
                     fontweight="bold", color=C["text"], pad=14)
        ax.tick_params(axis="both", labelsize=11, colors=C["subtext"])
        if proba is not None:
            pred_cls = "Oui" if proba >= 0.5 else "Non"
            ax.set_xlabel(f"Prédiction actuelle : {pred_cls}  ({proba*100:.1f}%)",
                          fontsize=11, color=C["yellow"], labelpad=8)
        self.cv_main.fig.subplots_adjust(left=0.18, right=0.95, bottom=0.14, top=0.90)
        self.cv_main.draw()

    def _draw_perf_table(self):
        self.cv_main.fig.clear()
        ax = self.cv_main.fig.add_subplot(111)
        ax.set_facecolor(C["base"])
        if AD.results_rf is None:
            ax.axis("off"); self.cv_main.draw(); return
        res_rf  = AD.results_rf; res_lr = AD.results_lr
        metrics = ["Accuracy", "F1-Score", "AUC-ROC"]
        rf_vals = [res_rf["accuracy"]*100, res_rf["f1"]*100, res_rf["auc"]*100]
        lr_vals = [res_lr["accuracy"]*100, res_lr["f1"]*100, res_lr["auc"]*100]
        x  = np.arange(len(metrics))
        w  = 0.35
        b1 = ax.bar(x - w/2, rf_vals, w, label="Random Forest",color=C["blue"],  alpha=0.85, edgecolor=C["base"], linewidth=0.5)
        b2 = ax.bar(x + w/2, lr_vals, w, label="Rég. Logistique",color=C["mauve"], alpha=0.85, edgecolor=C["base"], linewidth=0.5)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x()+bar.get_width()/2, h+0.4,
                        f"{h:.1f}%", ha="center", va="bottom", fontsize=10,
                        color=C["text"], fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=12)
        ax.set_ylim(70, 107)
        ax.set_ylabel("%", fontsize=11, color=C["subtext"])
        ax.set_title("Random Forest vs Rég. Logistique — Métriques de performance",fontsize=13, fontweight="bold", color=C["text"], pad=14)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C["surface1"]); ax.spines["bottom"].set_color(C["surface1"])
        ax.tick_params(colors=C["subtext"], labelsize=11)
        ax.yaxis.grid(True, color=C["surface1"], alpha=0.4, linewidth=0.6)
        ax.set_axisbelow(True)
        leg = ax.legend(fontsize=10, framealpha=0.15, edgecolor=C["surface1"])
        for t in leg.get_texts(): t.set_color(C["text"])
        self.cv_main.fig.subplots_adjust(left=0.12, right=0.96, bottom=0.10, top=0.90)
        self.cv_main.draw()

# page netoyage personalisé du dataset
class PageNettoyage(QWidget):
    def __init__(self):
        super().__init__()
        self._history: list = []
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(3500)
        self._toast_timer.timeout.connect(self._clear_toast)
        self._build()

    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(24,20,24,20); root.setSpacing(12)
        hdr = QHBoxLayout()
        hdr.addWidget(label_title("Nettoyage personnalisé"))
        hdr.addStretch()
        self.lbl_shape = QLabel("—")
        self.lbl_shape.setStyleSheet(f"color:{C['subtext']};font-size:11px;")
        hdr.addWidget(self.lbl_shape)
        root.addLayout(hdr)
        self.toast_bar = QLabel("")
        self.toast_bar.setFixedHeight(30)
        self.toast_bar.setAlignment(Qt.AlignCenter)
        self.toast_bar.setStyleSheet(
            f"background:{C['surface0']};border-radius:6px;"
            f"color:{C['green']};font-size:11px;font-weight:bold;padding:0 12px;"
        )
        self.toast_bar.setVisible(False)
        root.addWidget(self.toast_bar)
        root.addWidget(sep())

        tabs = QTabWidget()
        tabs.currentChanged.connect(lambda i: self._refresh_nan_table() if i == 0 else None)

        t1 = QWidget()
        t1_l = QVBoxLayout(t1); t1_l.setContentsMargins(12,12,12,12); t1_l.setSpacing(8)
        t1_l.addWidget(QLabel("Valeurs manquantes par colonne — se met à jour automatiquement.",styleSheet=f"color:{C['subtext']};font-size:11px;"))
        self.nan_table = QTableWidget()
        self.nan_table.setColumnCount(4)
        self.nan_table.setHorizontalHeaderLabels(["Colonne","Type","NaN","% manquant"])
        self.nan_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.nan_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t1_l.addWidget(self.nan_table, 1)
        tabs.addTab(t1, "Vue NaN")

        t2 = QWidget()
        t2_l = QVBoxLayout(t2); t2_l.setContentsMargins(12,12,12,12); t2_l.setSpacing(12)

        grp_rows = QGroupBox("Supprimer des lignes")
        rows_l = QVBoxLayout(grp_rows); rows_l.setSpacing(8)

        b_drop_all_nan = btn("Supprimer toutes les lignes avec au moins 1 NaN", "danger")
        b_drop_all_nan.clicked.connect(self._drop_rows_any_nan)
        b_drop_dup = btn("Supprimer les doublons")
        b_drop_dup.clicked.connect(self._drop_duplicates)

        col_row = QHBoxLayout(); col_row.setSpacing(8)
        self.col_drop_combo = QComboBox(); self.col_drop_combo.setFixedHeight(30)
        b_drop_col_nan = btn("Supprimer lignes NaN dans :", "danger")
        b_drop_col_nan.clicked.connect(self._drop_rows_nan_col)
        col_row.addWidget(b_drop_col_nan); col_row.addWidget(self.col_drop_combo, 1)

        rows_l.addWidget(b_drop_all_nan)
        rows_l.addWidget(b_drop_dup)
        rows_l.addLayout(col_row)
        t2_l.addWidget(grp_rows)
        grp_cols = QGroupBox("Supprimer une colonne entière")
        cols_l = QHBoxLayout(grp_cols)
        self.col_delete_combo = QComboBox(); self.col_delete_combo.setFixedHeight(30)
        b_del_col = btn("Supprimer la colonne", "danger")
        b_del_col.clicked.connect(self._delete_column)
        cols_l.addWidget(self.col_delete_combo, 1); cols_l.addWidget(b_del_col)
        t2_l.addWidget(grp_cols)
        t2_l.addStretch()
        tabs.addTab(t2, "Supprimer")

        t3 = QWidget()
        t3_l = QVBoxLayout(t3); t3_l.setContentsMargins(12,12,12,12); t3_l.setSpacing(12)
        grp_fill = QGroupBox("Imputation NaN")
        fill_l = QFormLayout(grp_fill); fill_l.setSpacing(10)

        self.fill_col_combo = QComboBox(); self.fill_col_combo.setFixedHeight(30)
        self.fill_method = QComboBox()
        self.fill_method.addItems(["Mode (valeur la plus fréquente)","Moyenne", "Médiane", "Valeur personnalisée"])
        self.fill_method.setFixedHeight(30)
        self.fill_custom = QLineEdit()
        self.fill_custom.setPlaceholderText("(si 'Valeur personnalisée')")
        self.fill_custom.setFixedHeight(30)

        fill_l.addRow("Colonne :", self.fill_col_combo)
        fill_l.addRow("Méthode :", self.fill_method)
        fill_l.addRow("Valeur  :", self.fill_custom)

        b_fill = btn("  Appliquer l'imputation  ", "success")
        b_fill.clicked.connect(self._fill_nan)
        fill_l.addRow("", b_fill)
        t3_l.addWidget(grp_fill)
        t3_l.addStretch()
        tabs.addTab(t3, "Remplir NaN")
        t4 = QWidget()
        t4_l = QVBoxLayout(t4); t4_l.setContentsMargins(12,12,12,12); t4_l.setSpacing(10)

        grp_edit = QGroupBox("Édition manuelle d'une cellule")
        edit_l   = QFormLayout(grp_edit); edit_l.setSpacing(10)
        self.edit_row   = QSpinBox(); self.edit_row.setRange(0, 999999); self.edit_row.setFixedHeight(30)
        self.edit_col   = QComboBox(); self.edit_col.setFixedHeight(30)
        self.edit_value = QLineEdit(); self.edit_value.setPlaceholderText("Nouvelle valeur…")
        self.edit_value.setFixedHeight(30)
        edit_l.addRow("Index ligne :", self.edit_row)
        edit_l.addRow("Colonne     :", self.edit_col)
        edit_l.addRow("Nouvelle val:", self.edit_value)
        t4_l.addWidget(grp_edit)

        self.edit_preview = QLabel("—")
        self.edit_preview.setWordWrap(True)
        self.edit_preview.setStyleSheet(
            f"color:{C['subtext']};font-size:11px;padding:6px;"
            f"background:{C['surface0']};border-radius:6px;")
        self.edit_value.textChanged.connect(self._update_edit_preview)
        self.edit_row.valueChanged.connect(self._update_edit_preview)
        self.edit_col.currentIndexChanged.connect(self._update_edit_preview)
        t4_l.addWidget(self.edit_preview)

        b_edit = btn("  Valider la modification  ", "success")
        b_edit.clicked.connect(self._apply_cell_edit)
        t4_l.addWidget(b_edit)

        t4_l.addWidget(QLabel("Journal des modifications :"))
        self.edit_log = QTextEdit(); self.edit_log.setReadOnly(True)
        self.edit_log.setMaximumHeight(110)
        t4_l.addWidget(self.edit_log)
        t4_l.addStretch()
        tabs.addTab(t4, "Édition cellule")
        root.addWidget(tabs, 1)

        bot = QHBoxLayout(); bot.setSpacing(10)
        self.btn_undo = btn("  ↩ Annuler  ")
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self._undo)
        b_reset_all = btn("  Réinitialiser tout  ")
        b_reset_all.clicked.connect(self._reset_to_raw)
        self.lbl_clean_status = QLabel("Aucune modification")
        self.lbl_clean_status.setStyleSheet(f"color:{C['subtext']};font-size:11px;")
        bot.addWidget(self.btn_undo); bot.addWidget(b_reset_all)
        bot.addStretch(); bot.addWidget(self.lbl_clean_status)
        root.addLayout(bot)

    def refresh_data(self):
        if AD.df_working is None: return
        self._update_combos()
        self._refresh_nan_table()
        self.lbl_shape.setText(
            f"{AD.df_working.shape[0]:,} lignes × {AD.df_working.shape[1]} colonnes")

    def _update_combos(self):
        df = AD.df_working
        if df is None: return
        cols = list(df.columns)
        for combo in [self.col_drop_combo, self.col_delete_combo,self.fill_col_combo, self.edit_col]:
            combo.blockSignals(True); combo.clear()
            combo.addItems(cols); combo.blockSignals(False)
        self.edit_row.setMaximum(max(0, len(df)-1))

    def _refresh_nan_table(self):
        if AD.df_working is None: return
        df = AD.df_working
        nan_counts  = df.isnull().sum()
        n_rows      = len(df)
        self.nan_table.setRowCount(len(df.columns))
        for i, col in enumerate(df.columns):
            n    = nan_counts[col]
            pct  = n / n_rows * 100 if n_rows else 0
            dtype_str = str(df[col].dtype)
            items = [col, dtype_str, str(n), f"{pct:.2f}%"]
            for j, val in enumerate(items):
                item = QTableWidgetItem(val)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if n > 0:
                    item.setBackground(QBrush(QColor(C["red"]).darker(200)))
                    item.setForeground(QBrush(QColor(C["yellow"])))
                self.nan_table.setItem(i, j, item)
        total_nan = nan_counts.sum()
        self.lbl_shape.setText(
            f"{AD.df_working.shape[0]:,} lignes × {AD.df_working.shape[1]} cols  "
            f"— {total_nan:,} NaN total")

    def _toast(self, msg: str, color: str = None):
        color = color or C["green"]
        self.toast_bar.setText(f"  ✔  {msg}")
        self.toast_bar.setStyleSheet(
            f"background:{C['surface0']};border-radius:6px;"
            f"color:{color};font-size:11px;font-weight:bold;padding:0 12px;"
        )
        self.toast_bar.setVisible(True)
        self.lbl_clean_status.setText(msg)
        self._toast_timer.start()

    def _clear_toast(self):
        self.toast_bar.setVisible(False)

    def _save_state(self):
        self._history.append(AD.df_working.copy())
        if len(self._history) > 10: self._history.pop(0)
        self._update_undo_btn()

    def _update_undo_btn(self):
        n = len(self._history)
        if n:
            self.btn_undo.setEnabled(True)
            self.btn_undo.setText(f"  ↩ Annuler  ({n})")
        else:
            self.btn_undo.setEnabled(False)
            self.btn_undo.setText("  ↩ Annuler  ")

    def _undo(self):
        if not self._history: return
        AD.df_working = self._history.pop()
        self._update_undo_btn()
        AD.notify(); self.refresh_data()
        self._toast("Dernière action annulée.", C["yellow"])
        self._log_action("Annulation.")

    def _reset_to_raw(self):
        if AD.df_raw is None: return
        reply = QMessageBox.question(self, "Réinitialiser",
            "Remettre toutes les données à l'état du fichier brut importé ?",
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            AD.df_working = AD.df_raw.copy()
            self._history.clear(); self._update_undo_btn()
            AD.notify(); self.refresh_data()
            self._toast("Données réinitialisées.", C["yellow"])
            self._log_action("Réinitialisation au fichier brut.")

    def _drop_rows_any_nan(self):
        if AD.df_working is None: return
        self._save_state()
        n_before = len(AD.df_working)
        AD.df_working = AD.df_working.dropna()
        n_after  = len(AD.df_working)
        removed  = n_before - n_after
        msg = f"{removed:,} lignes NaN supprimées  →  {n_after:,} restantes"
        self._toast(msg); self._log_action(msg)
        AD.notify(); self.refresh_data()

    def _drop_duplicates(self):
        if AD.df_working is None: return
        self._save_state()
        n_before = len(AD.df_working)
        AD.df_working = AD.df_working.drop_duplicates()
        n_after  = len(AD.df_working)
        msg = f"{n_before-n_after:,} doublons supprimés  →  {n_after:,} restantes"
        self._toast(msg); self._log_action(msg)
        AD.notify(); self.refresh_data()

    def _drop_rows_nan_col(self):
        if AD.df_working is None: return
        col = self.col_drop_combo.currentText()
        if col not in AD.df_working.columns: return
        n_nan = AD.df_working[col].isnull().sum()
        if n_nan == 0:
            self._toast(f"Aucun NaN dans '{col}'", C["yellow"]); return
        self._save_state()
        n_before = len(AD.df_working)
        AD.df_working = AD.df_working.dropna(subset=[col])
        n_after  = len(AD.df_working)
        msg = f"'{col}' : {n_before-n_after:,} lignes NaN supprimées  →  {n_after:,} restantes"
        self._toast(msg); self._log_action(msg)
        AD.notify(); self.refresh_data()

    def _delete_column(self):
        if AD.df_working is None: return
        col = self.col_delete_combo.currentText()
        if col not in AD.df_working.columns: return
        reply = QMessageBox.question(self, "Supprimer colonne",
            f"Supprimer définitivement la colonne '{col}' ?\n"
            f"Cette action peut être annulée avec le bouton Annuler.",
            QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes: return
        self._save_state()
        AD.df_working.drop(columns=[col], inplace=True)
        msg = f"Colonne '{col}' supprimée"
        self._toast(msg); self._log_action(msg)
        AD.notify(); self.refresh_data()

    def _fill_nan(self):
        if AD.df_working is None: return
        col    = self.fill_col_combo.currentText()
        method = self.fill_method.currentText()
        if col not in AD.df_working.columns: return
        n_nan = AD.df_working[col].isnull().sum()
        if n_nan == 0:
            self._toast(f"Aucun NaN dans '{col}'", C["yellow"]); return
        self._save_state()
        try:
            if "Mode" in method:
                val = AD.df_working[col].mode()[0]
            elif "Moyenne" in method:
                val = AD.df_working[col].mean()
            elif "Médiane" in method:
                val = AD.df_working[col].median()
            else:
                raw = self.fill_custom.text().strip()
                if not raw:
                    self._toast("Entrez une valeur personnalisée.", C["red"]); return
                val = raw
            AD.df_working[col].fillna(val, inplace=True)
            msg = f"'{col}' : {n_nan:,} NaN → '{val}'"
            self._toast(msg); self._log_action(msg)
            AD.notify(); self.refresh_data()
        except Exception as e:
            self._history.pop()  # annule le save_state
            self._update_undo_btn()
            QMessageBox.critical(self, "Erreur", str(e))

    def _update_edit_preview(self):
        if AD.df_working is None: return
        idx = self.edit_row.value()
        col = self.edit_col.currentText()
        new_val = self.edit_value.text()
        try:
            if col not in AD.df_working.columns:
                self.edit_preview.setText("Colonne introuvable."); return
            if idx >= len(AD.df_working):
                self.edit_preview.setText("Index hors limites."); return
            old_val = AD.df_working.iloc[idx][col]
            self.edit_preview.setText(
                f"Ligne {idx} / Colonne '{col}'  |  "
                f"Valeur actuelle : '{old_val}'  →  Nouvelle : '{new_val}'"
            )
        except Exception as e:
            self.edit_preview.setText(f"Erreur aperçu : {e}")

    def _apply_cell_edit(self):
        if AD.df_working is None:
            QMessageBox.warning(self,"Attention","Aucune donnée chargée."); return
        idx = self.edit_row.value()
        col = self.edit_col.currentText()
        new_raw = self.edit_value.text().strip()

        try:
            if col not in AD.df_working.columns:
                raise ValueError(f"Colonne '{col}' introuvable dans le dataset.")
            if idx < 0 or idx >= len(AD.df_working):
                raise IndexError(f"Index {idx} hors limites (0 … {len(AD.df_working)-1}).")

            old_val  = AD.df_working.iloc[idx][col]
            col_dtype = AD.df_working[col].dtype

            try:
                if pd.api.types.is_integer_dtype(col_dtype):
                    new_val = int(new_raw)
                elif pd.api.types.is_float_dtype(col_dtype):
                    new_val = float(new_raw)
                elif pd.api.types.is_bool_dtype(col_dtype):
                    if new_raw.lower() in ("true","1","oui","yes"):
                        new_val = True
                    elif new_raw.lower() in ("false","0","non","no"):
                        new_val = False
                    else:
                        raise ValueError(f"Valeur booléenne attendue (True/False). Reçu : '{new_raw}'")
                else:
                    new_val = str(new_raw)
            except ValueError as ve:
                raise ValueError(
                    f"Type incompatible pour la colonne '{col}' (type attendu : {col_dtype}).\n"
                    f"Raison : {ve}\n"
                    f"Valeur saisie : '{new_raw}'")

            self._save_state()
            actual_idx = AD.df_working.index[idx]
            AD.df_working.at[actual_idx, col] = new_val
            msg = (f"[OK] Ligne {idx} / '{col}' : '{old_val}' → '{new_val}'  "
                   f"(type : {col_dtype})")
            self.edit_log.append(msg)
            self.lbl_clean_status.setText(f"Cellule modifiée : ligne {idx}, col '{col}'")
            AD.notify(); self.refresh_data()

        except (ValueError, IndexError, TypeError, KeyError) as e:
            err_msg = (
                f"[ERREUR] Modification refusée — ligne {idx}, colonne '{col}'\n"
                f"Raison : {e}"
            )
            self.edit_log.append(err_msg)
            QMessageBox.critical(self, "Erreur de validation", str(e))
        except Exception as e:
            err_msg = f"[ERREUR inattendue] {e}"
            self.edit_log.append(err_msg)
            QMessageBox.critical(self, "Erreur", str(e))

    def _log_action(self, msg):
        self.edit_log.append(f"[ACTION] {msg}")

NAV_ITEMS = [
    ("🗂","Import / Export",  "Charger et exporter des données CSV"),
    ("📋", "Tableau",          "Visualiser et explorer les données"),
    ("📊","Visualisation",  "22 graphes avec filtres dynamiques"),
    ("🤖", "Simulation ML",    "Prédiction Random Forest & Rég. Log."),
    ("🧹","Nettoyage",        "Nettoyage personnalisé du dataset"),
]

# fenetre princ + sidebar de navigation
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Heart Attack Risk China — Analyse & Prédiction  ·  Remi Kalkan L3 SDN")
        self.resize(1440, 860)
        self.setMinimumSize(1100, 700)

        central = QWidget(); self.setCentralWidget(central)
        main_l  = QHBoxLayout(central); main_l.setContentsMargins(0,0,0,0); main_l.setSpacing(0)

        self.sidebar = QWidget(); self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(200)
        sb_l = QVBoxLayout(self.sidebar)
        sb_l.setContentsMargins(0,0,0,16); sb_l.setSpacing(0)

        logo_w = QWidget()
        logo_w.setStyleSheet(f"background:{C['crust']}; border-bottom:1px solid {C['surface1']};")
        logo_l = QVBoxLayout(logo_w); logo_l.setContentsMargins(14,18,14,18); logo_l.setSpacing(2)
        icon_lbl = QLabel("🫀"); icon_lbl.setStyleSheet("font-size:32px;")
        icon_lbl.setAlignment(Qt.AlignCenter)
        title_lbl = QLabel("HeartRisk\nAnalyse IA")
        title_lbl.setStyleSheet(f"color:{C['blue']}; font-size:13px; font-weight:bold;")
        title_lbl.setAlignment(Qt.AlignCenter)
        sub_lbl = QLabel("Remi Kalkan · L3 SDN")
        sub_lbl.setStyleSheet(f"color:{C['subtext']}; font-size:9px;")
        sub_lbl.setAlignment(Qt.AlignCenter)
        logo_l.addWidget(icon_lbl); logo_l.addWidget(title_lbl); logo_l.addWidget(sub_lbl)
        sb_l.addWidget(logo_w)
        sb_l.addSpacing(10)

        self.nav_btns: list[QPushButton] = []
        self.pages_stack = QStackedWidget()
        for idx, (ico, name, tip) in enumerate(NAV_ITEMS):
            b = QPushButton(f"  {ico}  {name}")
            b.setObjectName("nav"); b.setFixedHeight(46)
            b.setToolTip(tip); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda checked, i=idx: self._switch_page(i))
            sb_l.addWidget(b)
            self.nav_btns.append(b)

        sb_l.addStretch()

        self.sb_status = QLabel("Aucune donnée")
        self.sb_status.setStyleSheet(f"color:{C['subtext']}; font-size:10px;")
        self.sb_status.setAlignment(Qt.AlignCenter); self.sb_status.setWordWrap(True)
        sb_l.addWidget(self.sb_status)
        sb_l.addSpacing(4)
        version_lbl = QLabel("v2.0  —  PyQt5 + sklearn")
        version_lbl.setStyleSheet(f"color:{C['overlay0']}; font-size:9px;")
        version_lbl.setAlignment(Qt.AlignCenter)
        sb_l.addWidget(version_lbl)

        main_l.addWidget(self.sidebar)

        self.pg_import = PageImport()
        self.pg_tableau = PageTableau()
        self.pg_visu   = PageVisu()
        self.pg_simu  = PageSimulation()
        self.pg_nettoyage= PageNettoyage()

        for pg in [self.pg_import, self.pg_tableau, self.pg_visu, self.pg_simu, self.pg_nettoyage]:
            self.pages_stack.addWidget(pg)
        main_l.addWidget(self.pages_stack, 1)

        self.pg_import.data_loaded.connect(self._on_data_loaded)
        AD.on_data_changed(self._on_data_changed_global)

        self._switch_page(0)

    def _switch_page(self, idx):
        self.pages_stack.setCurrentIndex(idx)
        for i, b in enumerate(self.nav_btns):
            b.setObjectName("nav_active" if i == idx else "nav")
            b.setStyleSheet("")
            b.style().unpolish(b); b.style().polish(b)

    def _on_data_loaded(self):
        self._on_data_changed_global()
        self._switch_page(1)

    def _on_data_changed_global(self):
        if AD.df_working is None: return
        n, c = AD.df_working.shape
        self.sb_status.setText(f"{n:,} lignes\n{c} colonnes")
        try: self.pg_tableau.refresh_data()
        except: pass
        try: self.pg_visu.refresh_data()
        except: pass
        try: self.pg_nettoyage.refresh_data()
        except: pass

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout,"reconfigure") else None
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window,QColor(C["base"]))
    palette.setColor(QPalette.WindowText, QColor(C["text"]))
    palette.setColor(QPalette.Base,QColor(C["mantle"]))
    palette.setColor(QPalette.AlternateBase,QColor(C["crust"]))
    palette.setColor(QPalette.Text,QColor(C["text"]))
    palette.setColor(QPalette.Button,QColor(C["surface0"]))
    palette.setColor(QPalette.ButtonText,QColor(C["text"]))
    palette.setColor(QPalette.Highlight,QColor(C["blue"]))
    palette.setColor(QPalette.HighlightedText,QColor(C["base"]))
    app.setPalette(palette)

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
