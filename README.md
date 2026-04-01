# Bike Sharing Drift Monitoring

Ce projet utilise **Evidently AI** pour surveiller la performance et la dérive (drift) d'un modèle de prédiction de demande de vélos en libre-service (UCI Bike Sharing Dataset).

## Configuration de l'environnement

Il est recommandé d'utiliser un environnement virtuel :

```bash
# Installation de venv si nécessaire
sudo apt install python3.12-venv

# Création et activation de l'environnement
python3 -m venv venv
source venv/bin/activate

# Installation des dépendances
pip install -r requirements.txt
```

## Exécution du projet

Le script `main.py` exécute l'ensemble du pipeline :
1. Téléchargement et préparation des données.
2. Entraînement d'un `RandomForestRegressor` sur les données de Janvier 2011.
3. Génération des rapports Evidently (Validation, Production, Monitoring Hebdomadaire).
4. Analyse de la dérive (Target & Data Drift) pour les périodes critiques.

Command pour exécuter le script :
```bash
python3 main.py
```

## Visualisation des rapports

Une fois le script terminé, vous pouvez visualiser les rapports dans l'interface Evidently :
```bash
evidently ui --workspace bike_share_workspace
```

---

## Réponses à l'analyse

### 1. Après l'étape 4, expliquez ce qui a changé au cours des semaines 1, 2 et 3.
Nous observons une dégradation constante de la précision du modèle au fil des semaines de février :
- **Semaine 1** : MAE ~13.53
- **Semaine 2** : MAE ~15.21
- **Semaine 3** : MAE ~24.76

On note une augmentation brutale de l'erreur (MAE) en Semaine 3, ce qui indique que le modèle entraîné sur Janvier devient de moins en moins performant à mesure que l'on s'éloigne de sa période de référence.

### 2. Après l'étape 5, expliquez ce qui semble être la cause première de la dérive.
L'analyse de la dérive de la cible (**Target Drift**) pour la semaine la plus défavorable (Semaine 3) montre un changement significatif dans la distribution de la variable `cnt`. En comparant avec les données de Janvier, on constate que la demande globale et les pics d'utilisation ont évolué, rendant les prédictions du modèle initial obsolètes.

### 3. Après l'étape 6, expliquez quelle stratégie appliquer.
L'analyse de la dérive des données (**Data Drift**) montre que **toutes les variables numériques** (`temp`, `atemp`, `hum`, `windspeed`) ont subi une dérive majeure (Dataset Drift = True). Cela s'explique par le changement saisonnier et les variations météorologiques entre Janvier et la fin Février.

**Stratégie recommandée :**
Il est nécessaire de **réentraîner le modèle** en incluant les données de Février pour capturer ces nouvelles tendances saisonnières. À l'avenir, une stratégie de **réentraînement glissant (sliding window)** ou un déclenchement automatique du réentraînement dès qu'une dérive majeure est détectée (`DataDrift >= 0.5`) devrait être mis en place.
