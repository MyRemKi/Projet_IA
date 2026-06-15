# Scripts autonomes — Heart Attack China

Ces trois scripts ont précédé l'application PyQt5. Ils fonctionnent de manière indépendante, en ligne de commande ou avec leur propre fenêtre Tkinter, et n'ont pas besoin que app_cardiaque.py soit lancé.

Tous les scripts s'attendent à trouver heart_attack_china.csv dans le répertoire courant au moment de leur exécution.

---

## nettoyage_dataset.py

Script CLI pur (pas d'interface graphique). Il effectue le nettoyage du dataset brut en cinq étapes imprimées dans le terminal :

1. Chargement de heart_attack_china.csv et affichage du nombre de lignes et colonnes.
2. Diagnostic avant nettoyage : décompte des NaN par colonne et des chaînes vides ou composées uniquement d'espaces.
3. Remplacement de toutes les chaînes vides/blanches par NaN, puis suppression des lignes contenant au moins un NaN.
4. Affichage du bilan : lignes avant, lignes retirées (avec pourcentage), lignes restantes.
5. Vérification post-nettoyage : confirmation qu'il ne reste aucune valeur manquante, puis sauvegarde.

**Fichier lu :** heart_attack_china.csv  
**Fichier écrit :** heart_attack_china_clean.csv

bash
python nettoyage_dataset.py


La sortie est entièrement imprimée dans le terminal. Aucune interaction n'est requise.

---

## visualisation_cardiaque.py

Script standalone qui ouvre une fenêtre **Tkinter** avec une interface graphique de visualisation. Il charge heart_attack_china.csv, effectue un pré-traitement minimal (suppression de Patient_ID et Province, imputation de Education_Level par mode régional, création d'une colonne Age_Group) et propose un explorateur graphique interactif.

L'interface permet de sélectionner un type de graphique parmi les disponibles, d'appliquer des filtres (genre, région, tranche d'âge…) et de naviguer entre les visualisations. La barre d'outils Matplotlib standard est intégrée pour zoomer, déplacer et exporter les figures en image.

**Fichier lu :** heart_attack_china.csv  
**Fichiers écrits :** aucun (les exports graphiques sont à la main via la barre Matplotlib)

bash
python visualisation_cardiaque.py


Une fenêtre s'ouvre immédiatement après le chargement du CSV (quelques secondes sur 180 000 lignes).

---

## simulation_ml_cardiaque.py

Script standalone **Tkinter** d'entraînement et de prédiction. Il charge heart_attack_china.csv, reconstruit une variable cible à partir d'un score clinique ACC/AHA (la colonne Heart_Attack originale étant aléatoire et inutilisable), encode les variables ordinales et nominales, puis entraîne un **Random Forest** (n_estimators=150, max_depth=12).

L'interface expose un formulaire de profil patient avec les principales variables du dataset (données démographiques, antécédents, mode de vie, biologie, contexte socio-économique). Après entraînement, un clic sur le bouton de prédiction calcule le score de risque pour le profil saisi et affiche une jauge animée, l'importance des variables et les métriques du modèle (accuracy, F1, AUC, matrice de confusion) directement dans la fenêtre.

**Fichier lu :** heart_attack_china.csv  
**Fichiers écrits :** aucun

bash
python simulation_ml_cardiaque.py


Le premier lancement peut prendre 10 à 30 secondes selon la machine, le temps d'encoder 180 000 lignes et d'entraîner la forêt.
