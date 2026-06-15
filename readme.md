# Application PyQt5 — Data Science Cardiaque (Chine)

Rendu de **Rémi Kalkan** — L3 SDN 2025-2026.

Application desktop PyQt5 pour l'exploration, la visualisation et la simulation ML sur le dataset heart_attack_china.csv (180 000 lignes de données cardiaques collectées en Chine).

---

## Installation

**Dépendances Python requises :**

PyQt5==5.15.11
pandas>=2.0
matplotlib>=3.9
seaborn>=0.13
scipy
scikit-learn
numpy


Installation en une commande :

bash
pip install PyQt5==5.15.11 "pandas>=2.0" "matplotlib>=3.9" "seaborn>=0.13" scipy scikit-learn numpy


**Lancer l'application :**

bash
python app_cardiaque.py


Le fichier heart_attack_china.csv doit se trouver dans le même répertoire que app_cardiaque.py.

---

## Pages de l'application

### 1. Import / Export

Chargement du CSV par drag & drop ou via le sélecteur de fichier. Le chargement se fait en arrière-plan (LoadThread) pour ne pas bloquer l'interface. Une fois le fichier chargé, l'interface affiche les statistiques du dataset : nombre de lignes, de colonnes, valeurs NaN, taille en mémoire.

Deux exports sont disponibles :
- **Export brut** — le dataset tel quel après chargement
- **Export nettoyé** — le dataset après application des traitements effectués en page Nettoyage

---

### 2. Tableau des données

Visualisation tabulaire du dataset chargé. Les données sont paginées par blocs de 50 lignes, navigables avec les boutons ◀ / ▶. Chaque colonne est triable par clic sur son en-tête. Un champ de recherche texte filtre les lignes en temps réel sur toutes les colonnes.

---

### 3. Visualisation

Onze graphiques disponibles en carousel ◀ / ▶ :

1. Histogramme facetté (distribution par variable catégorielle)
2. Donut imbriqué (double catégorie)
3. Courbe de risque avec intervalle de confiance à 95 %
4. Boîtes à moustaches groupées
5. Violin split (comparaison deux groupes)
6. Camembert des facteurs de risque
7. Barres 100 % empilées
8. Heatmap des corrélations
9. Hexbin densité (deux variables numériques)
10. Courbes superposées multi-groupes
11. Barplot interactif

Chaque graphique expose des filtres dynamiques (genre, tranche d'âge, région, etc.). Les filtres s'appliquent automatiquement avec un debounce de 350 ms : pas besoin de valider, le graphique se redessine à la volée.

---

### 4. Simulation ML

Formulaire à 25 paramètres représentant le profil d'un patient (âge, sexe, antécédents, mode de vie, données biologiques, contexte socio-économique).

Deux modèles sont entraînés en parallèle sur un thread séparé pour ne pas bloquer l'UI :
- **Random Forest** (forêt aléatoire)
- **Régression Logistique**

Les résultats affichés après entraînement et prédiction :
- Jauge de risque cardiaque (0–100 %)
- Importance des variables (Random Forest)
- Contribution du profil patient à la prédiction
- Matrice de confusion
- Métriques comparatives RF vs Régression Logistique (accuracy, F1, AUC)

---

### 5. Nettoyage

Quatre onglets dédiés au nettoyage interactif du dataset :

1. **Vue NaN** — tableau des valeurs manquantes par colonne, avec rafraîchissement automatique après chaque action
2. **Suppression** — suppression de lignes ou de colonnes entières
3. **Imputation** — remplacement des valeurs manquantes par mode, mean, median ou une valeur personnalisée
4. **Édition cellule** — modification directe d'une cellule avec validation de type (try/catch) pour éviter les erreurs de type silencieuses

Toutes les modifications sont enregistrées dans un historique annulable jusqu'à 10 étapes en arrière.

---

## Tutorial : faire une simulation ML

Voici comment obtenir une prédiction de risque cardiaque pour un patient fictif, de A à Z.

**Étape 1 — Charger les données**

Aller sur la page **Import / Export**, faire glisser heart_attack_china.csv dans la zone de drop (ou cliquer pour parcourir). Attendre que la barre de progression disparaisse et que les statistiques s'affichent.

**Étape 2 — Aller sur la page Simulation**

Cliquer sur l'onglet **Simulation ML** dans la barre de navigation.

**Étape 3 — Remplir le profil patient**

Renseigner les 25 champs du formulaire : données démographiques (âge, sexe, région), antécédents médicaux (hypertension, diabète, antécédent cardiaque…), mode de vie (tabac, activité physique, alimentation…), données biologiques (cholestérol, pression artérielle, IMC…) et contexte socio-économique (revenu, accès aux soins…).

**Étape 4 — Entraîner les modèles**

Cliquer sur le bouton **Entraîner**. L'entraînement se fait en arrière-plan ; une barre de progression indique l'avancement. Ne pas interagir avec les autres pages pendant ce temps.

**Étape 5 — Attendre la fin de l'entraînement**

Lorsque l'entraînement est terminé, les métriques RF et LR s'affichent dans le panneau de droite (accuracy, F1, AUC, matrice de confusion).

**Étape 6 — Lancer la prédiction**

Cliquer sur **Prédire**. La jauge de risque s'anime et affiche le pourcentage de risque estimé pour le profil renseigné.

**Étape 7 — Interpréter les résultats**

Naviguer avec ◀ / ▶ entre les graphiques de résultats :
- L'**importance des variables** indique quels facteurs pèsent le plus dans le modèle en général.
- La **contribution patient** montre quels paramètres du profil tirent la prédiction vers le haut ou le bas.
- La **matrice de confusion** et les métriques permettent de jauger la fiabilité du modèle sur le jeu de test.
