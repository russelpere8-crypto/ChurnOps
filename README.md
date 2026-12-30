#  ChurnOps — Plateforme MLOps de prédiction du désabonnement client

<p align="center">

**De la donnée brute à une API de Machine Learning conteneurisée.**

Une plateforme de bout en bout pour analyser le comportement des clients, prédire leur risque de désabonnement et exposer les prédictions à travers une API.

</p>

---

## 🎬 Project Demo


https://github.com/user-attachments/assets/6e99de77-c31a-45ff-ac91-19a37deeccf0


## 📌 Présentation du projet

**ChurnOps** est un projet de Machine Learning Engineering et de MLOps consacré à la prédiction du désabonnement client (*Customer Churn Prediction*).

L'objectif est de construire une chaîne complète permettant de transformer des données clients en prédictions exploitables par une application.

Le projet couvre les principales étapes d'un cycle de vie Machine Learning :

- Exploration et contrôle de la qualité des données.
- Nettoyage et préparation des données.
- Construction de pipelines de prétraitement.
- Entraînement et comparaison de modèles.
- Optimisation du seuil de décision.
- Suivi des expériences avec MLflow.
- Sauvegarde et chargement du modèle final.
- Déploiement d'une API REST avec FastAPI.
- Conteneurisation avec Docker.
- Tests automatisés avec Pytest.
- Intégration continue avec GitHub Actions.

**L'objectif final :** disposer d'un système capable de recevoir les informations d'un client et de retourner une prédiction accompagnée de sa probabilité de désabonnement.

---

## 🎯 Problématique métier

La perte de clients représente un enjeu important pour les entreprises proposant des services par abonnement.

Identifier les clients susceptibles de résilier leur contrat permet notamment de :

- Repérer les profils présentant un risque élevé de départ.
- Anticiper les pertes potentielles de clients.
- Prioriser les actions de fidélisation.
- Aider les équipes métier à prendre des décisions fondées sur les données.

ChurnOps traite cette problématique comme un problème de **classification binaire supervisée**.

La variable cible est `Churn` :

| Valeur | Signification |
|---|---|
| `0` | Le client ne résilie pas |
| `1` | Le client résilie |

---

## 🎬 Project Demo 2


![FastAPI Demo](docs/images/FastApi.png)


![MLflow Demo](docs/images/MLflow.png)



<img width="1366" height="728" alt="TrainingRun" src="https://github.com/user-attachments/assets/5e172e37-5e61-4556-b85d-12ede157e980" />



## 📊 1. Dataset et compréhension des données

### Source des données

Le projet utilise le dataset **IBM Telco Customer Churn**, distribué sur Kaggle.

🔗 **Accès direct au dataset :**

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Ce dataset contient des informations relatives aux clients d'une entreprise de télécommunications : ancienneté, contrat, facturation, services souscrits et statut de désabonnement.

### Structure initiale

| Indicateur | Valeur |
|---|---:|
| Nombre de clients | 7 043 |
| Nombre de colonnes initiales | 21 |
| Clients sans désabonnement | 5 174 |
| Clients ayant résilié | 1 869 |
| Taux de désabonnement | 26,53 % |
| Taux de non-désabonnement | 73,47 % |

La distribution de la variable cible révèle un déséquilibre entre les deux classes. Ce point est important, car un modèle pourrait obtenir une accuracy relativement élevée tout en détectant insuffisamment les clients qui résilient.

### Organisation des données

```text
data/
├── raw/
│   └── Telco-Customer-Churn.csv
│
└── processed/
    └── telco_churn_clean.csv
```

Les données brutes et préparées sont conservées localement et ne sont pas incluses dans le dépôt Git.

---

## 🧹 2. Nettoyage et préparation des données

Le nettoyage est réalisé dans :

`src/data/clean_data.py`

Les principales opérations effectuées sont :

1. Suppression de la colonne `customerID`, qui constitue un identifiant et n'apporte pas de valeur prédictive directe.
2. Conversion de `TotalCharges` en variable numérique.
3. Traitement des 11 valeurs vides de `TotalCharges`, correspondant aux clients dont `tenure = 0`, en les remplaçant par zéro.
4. Vérification des valeurs manquantes et de la structure du dataset.
5. Encodage de la variable cible `Churn`.

### Résultat après nettoyage

| Indicateur | Résultat |
|---|---:|
| Lignes | 7 043 |
| Colonnes | 20 |
| Valeurs manquantes restantes | 0 |
| Valeurs vides de `TotalCharges` traitées | 11 |

### Contrôle de la qualité

Deux scripts sont disponibles pour inspecter les données :

- `scripts/inspect_data.py`
- `scripts/check_data_quality.py`

Ils permettent notamment d'examiner la structure des données et de contrôler leur qualité avant l'entraînement.

---

## ⚙️ 3. Feature Engineering et prétraitement

Le prétraitement est intégré au pipeline Machine Learning afin de garantir que les transformations appliquées pendant l'entraînement soient également utilisées lors de la prédiction.

### Variables numériques

Les variables numériques sont traitées avec :

- Imputation par la médiane.
- Standardisation avec `StandardScaler`.

### Variables catégorielles

Les variables catégorielles sont traitées avec :

- Imputation par la modalité la plus fréquente.
- Encodage One-Hot avec `OneHotEncoder(handle_unknown="ignore")`.

### Gestion du déséquilibre des classes

Les modèles utilisent :

`class_weight="balanced"`

Cette configuration ajuste le poids accordé aux classes afin de mieux prendre en compte la classe minoritaire correspondant aux clients ayant résilié.

### Séparation des données

Les données sont divisées en ensembles d'entraînement et de test :

- 80 % pour l'entraînement.
- 20 % pour le test.
- `stratify` pour préserver la distribution des classes.
- `random_state=42` pour assurer la reproductibilité.

---

## 🤖 4. Entraînement et comparaison des modèles

Deux algorithmes ont été entraînés et comparés.

### Logistic Regression

La régression logistique est utilisée comme modèle de classification binaire.

Ses avantages dans ce projet :

- Modèle relativement léger.
- Temps d'entraînement raisonnable.
- Probabilités de prédiction exploitables.
- Bonne interprétabilité relative.
- Facilité d'intégration dans une API.

### Random Forest

Random Forest constitue le second modèle candidat.

Il permet de capturer des relations non linéaires et des interactions entre variables grâce à une combinaison d'arbres de décision.

### Comparaison

Les modèles ont été évalués avec plusieurs indicateurs :

| Métrique | Objectif |
|---|---|
| Accuracy | Mesurer la proportion globale de prédictions correctes |
| Precision | Mesurer la proportion de prédictions positives réellement positives |
| Recall | Mesurer la proportion de clients ayant résilié correctement détectés |
| F1-score | Équilibrer précision et rappel |
| ROC-AUC | Évaluer la capacité de discrimination du modèle |

Les scripts associés sont :

```text
src/models/
├── train.py
├── train_mlflow.py
└── select_model.py
```

Le modèle retenu pour l'API est **Logistic Regression**.

Il est sauvegardé sous la forme :

`artifacts/logistic_regression_final.joblib`

---

## 📈 5. Résultats du modèle final

Les métriques enregistrées dans la configuration finale du modèle sont :

| Métrique | Résultat |
|---|---:|
| Accuracy | 77,15 % |
| Precision | 55,88 % |
| Recall | 66,04 % |
| F1-score | 60,54 % |
| ROC-AUC | 83,21 % |

Ces résultats sont ceux enregistrés dans `artifacts/model_selection.json`.

### Comment interpréter ces résultats ?

- **Accuracy de 77,15 % :** environ 77 % des observations de test sont correctement classées.
- **Precision de 55,88 % :** parmi les clients prédits comme susceptibles de résilier, environ 56 % appartiennent effectivement à la classe positive.
- **Recall de 66,04 % :** le modèle détecte environ 66 % des clients ayant réellement résilié.
- **F1-score de 60,54 % :** compromis entre précision et rappel.
- **ROC-AUC de 83,21 % :** le modèle présente une capacité de discrimination intéressante entre les deux classes.

L'accuracy n'est donc pas le seul indicateur à considérer, notamment en présence d'un déséquilibre des classes.

---

## 🎚️ 6. Optimisation du seuil de décision

Un point important du projet est la distinction entre la probabilité calculée par le modèle et la décision finale.

Par défaut, une classification binaire utilise souvent un seuil de 0,50. Dans ChurnOps, le seuil final configuré est :

**0,65**

La règle de décision est :

```python
prediction = int(probability >= THRESHOLD)
```

| Probabilité calculée | Décision |
|---|---|
| 0,80 | Churn |
| 0,65 | Churn |
| 0,64 | No Churn |
| 0,30 | No Churn |

Le seuil est chargé depuis la configuration du modèle :

`artifacts/model_selection.json`

Les fichiers associés à l'étude des seuils sont :

- `src/models/optimize_threshold.py`
- `artifacts/best_thresholds.json`
- `artifacts/threshold_comparison.csv`

### Pourquoi ne pas utiliser systématiquement 0,50 ?

Le seuil influence directement le compromis entre les faux positifs et les faux négatifs.

Un seuil plus élevé rend la classification positive plus exigeante. Il peut ainsi limiter certaines alertes injustifiées, mais risque également de laisser passer davantage de clients qui vont réellement résilier.

Le choix de 0,65 constitue donc un paramètre de décision important du système. Il ne faut pas le confondre avec une modification de la probabilité produite par le modèle.

---

## 🧪 7. Suivi des expériences avec MLflow

MLflow est utilisé pour suivre les expériences d'entraînement.

Il permet de conserver une trace des exécutions et de faciliter la comparaison des résultats des modèles.

Le suivi concerne notamment :

- Les expériences d'entraînement.
- Les paramètres des modèles.
- Les métriques calculées.
- Les différentes exécutions (*runs*).

L'entraînement avec suivi MLflow est implémenté dans :

`src/models/train_mlflow.py`

### Lancement de l'interface MLflow

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Interface accessible à :

http://127.0.0.1:5000

La base locale `mlflow.db` et le dossier `mlruns/` ne sont pas publiés dans le dépôt Git.

---

## 🚀 8. API de prédiction avec FastAPI

Le modèle final est exposé à travers une API REST développée avec FastAPI.

Fichier principal :

`src/api/main.py`

L'API charge le modèle sauvegardé ainsi que sa configuration, notamment le seuil de décision.

### Endpoints disponibles

| Méthode | Endpoint | Fonction |
|---|---|---|
| GET | `/` | Informations générales sur l'API |
| GET | `/health` | Vérification de l'état de santé et du chargement du modèle |
| POST | `/predict` | Prédiction du risque de désabonnement |

### Documentation interactive

FastAPI génère automatiquement une documentation Swagger :

http://localhost:8001/docs

### Validation des entrées

Les données envoyées à l'endpoint `/predict` sont validées avec Pydantic.

Le schéma `CustomerData` attend 19 variables client, parmi lesquelles :

- `tenure`
- `Contract`
- `InternetService`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`

Des contraintes sont appliquées aux variables numériques, par exemple sur `SeniorCitizen`, `tenure`, `MonthlyCharges` et `TotalCharges`.

### Exemple de réponse

```json
{
  "prediction": "Churn",
  "churn_probability": 0.8077,
  "threshold": 0.65,
  "model": "logistic_regression"
}
```

Interprétation :

- `prediction` : classe prédite par le modèle.
- `churn_probability` : probabilité estimée de désabonnement.
- `threshold` : seuil utilisé pour prendre la décision.
- `model` : modèle utilisé pour la prédiction.

Dans cet exemple, la probabilité estimée est de 80,77 %. Comme elle dépasse le seuil de 65 %, le système retourne `Churn`.

---

## 🐳 9. Conteneurisation avec Docker

L'API et son modèle final sont empaquetés dans une image Docker.

Le projet utilise un `Dockerfile` basé sur Python 3.15 Slim.

L'image installe les dépendances nécessaires à l'exécution de l'API et copie les fichiers indispensables :

- Le code de l'API.
- Le modèle Logistic Regression final.
- La configuration de sélection du modèle.

### Construction de l'image

```powershell
docker build -t churnops-api:1.0 .
```

### Lancement du conteneur

```powershell
docker run -d --name churnops-api -p 8001:8000 churnops-api:1.0
```

### Accès à l'application

- API : http://localhost:8001
- Swagger : http://localhost:8001/docs
- Health check : http://localhost:8001/health

Le port 8001 de la machine hôte est redirigé vers le port 8000 du conteneur.

---

## 🧪 10. Tests automatisés

Les tests sont développés avec Pytest et HTTPX.

Fichier :

`tests/test_api.py`

Trois tests automatisés ont été exécutés avec succès.

| Test | Vérification |
|---|---|
| `test_health` | Vérifie l'état de santé de l'API et le chargement du modèle |
| `test_predict_valid_customer` | Vérifie une requête de prédiction valide |
| `test_predict_invalid_customer` | Vérifie le rejet d'une entrée incomplète |

### Exécution

```powershell
uv run pytest tests/ -v
```

Résultat obtenu :

```text
3 passed
```

Ces tests valident le comportement de l'API et la structure des réponses. Ils ne constituent pas, à eux seuls, une preuve de performance du modèle sur de nouvelles données.

---

## 🔄 11. Intégration continue avec GitHub Actions

Un workflow CI est configuré dans :

`.github/workflows/ci.yml`

Il est déclenché lors des événements `push` et `pull_request` sur les branches `main` et `master`.

Le workflow prévoit :

1. Le checkout du dépôt.
2. La configuration de Python.
3. L'installation des dépendances.
4. L'exécution des tests automatisés Pytest.

L'objectif est de détecter rapidement les régressions et de vérifier le fonctionnement des tests à chaque modification du projet.

---

## 🏗️ 12. Architecture du projet

```text
ChurnOps/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── artifacts/
│   ├── logistic_regression_final.joblib
│   ├── model_selection.json
│   ├── final_model_comparison.csv
│   ├── best_thresholds.json
│   └── threshold_comparison.csv
│
├── docs/
│   └── images/
│       ├── ChurnOps.mp4
│       ├── FastApi.png
│       ├── MLflow.png
│       └── TrainingRuns.png
│
├── scripts/
│   ├── check_data_quality.py
│   └── inspect_data.py
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── data/
│   │   └── clean_data.py
│   │
│   ├── features/
│   │
│   ├── models/
│   │   ├── optimize_threshold.py
│   │   ├── select_model.py
│   │   ├── train.py
│   │   └── train_mlflow.py
│   │
│   └── monitoring/
│
├── tests/
│   └── test_api.py
│
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🖥️ 13. Démonstration visuelle

### API FastAPI

![Documentation interactive FastAPI](docs/images/FastApi.png)

### Suivi des expériences MLflow

![Interface MLflow](docs/images/MLflow.png)

### Exécutions d'entraînement

![Runs d'entraînement](docs/images/TrainingRuns.png)

### Vidéo de démonstration

🎬 [Voir la démonstration complète de ChurnOps](docs/images/ChurnOps.mp4)

---

## 🛠️ 14. Technologies utilisées

| Domaine | Technologies |
|---|---|
| Langage | Python |
| Manipulation des données | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Suivi des expériences | MLflow |
| API REST | FastAPI, Pydantic |
| Sérialisation du modèle | Joblib |
| Conteneurisation | Docker |
| Tests | Pytest, HTTPX |
| CI/CD | GitHub Actions |
| Environnement de développement | PyCharm, uv |

---

## 🔮 15. Améliorations envisageables

Plusieurs évolutions pourraient enrichir la plateforme :

- Mettre en place une surveillance continue de la qualité des données.
- Ajouter une détection de dérive des données (*data drift*) et des performances (*model drift*).
- Automatiser le réentraînement du modèle.
- Mettre en place un registre de modèles et une stratégie de versionnement.
- Ajouter une authentification à l'API.
- Déployer le service sur une infrastructure cloud.
- Ajouter une supervision des performances et de la disponibilité de l'API.

Ces éléments constituent des pistes d'évolution et ne sont pas présentés comme des fonctionnalités déjà implémentées.

---

## 💡 Conclusion

ChurnOps illustre la construction d'une solution Machine Learning allant au-delà de l'entraînement d'un simple modèle.

Le projet relie la préparation des données, l'expérimentation, la sélection du modèle, la gestion du seuil de décision, l'exposition des prédictions par API et la conteneurisation.

Il met ainsi en pratique plusieurs compétences essentielles en **Machine Learning Engineering, Data Science et MLOps**.

**De la donnée à la décision. De l'expérimentation à la production.**

🚀 **ChurnOps — Predict. Monitor. Improve.**
