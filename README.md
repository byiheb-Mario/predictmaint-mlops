# PredictMaint : plateforme MLOps de prédiction des pannes d'une machine-outil

Projet intégrateur du cours *Mise en production et déploiement de solutions IA (MLOps)*.
Auteur : Iheb Ben Yahia (travail individuel).

Un modèle de classification prédit, à partir des mesures d'une machine-outil (températures, vitesse, couple, usure de l'outil), si une panne est imminente. Le projet couvre toute la chaîne de mise en production : pipeline reproductible, suivi des expériences, API conteneurisée, CI/CD, monitoring, détection de dérive, réentraînement et rollback.

## Architecture

```mermaid
flowchart LR
    UCI[(UCI AI4I 2020)] --> ING[Extraction] --> PREP[Validation Pandera<br/>Feature engineering<br/>Split 70/15/15]
    PREP --> TRAIN[Entraînement<br/>4 modèles + Optuna]
    TRAIN --> MLF[(MLflow<br/>PostgreSQL + MinIO)]
    MLF -- alias champion --> API[API FastAPI<br/>Docker]
    API -- /metrics --> PROM[Prometheus] --> GRAF[Grafana]
    API -- logs JSON --> ALLOY[Alloy] --> LOKI[Loki] --> GRAF
    PROM -- alertes --> ALERT[Alertes dérive / technique]
    API -.-> DRIFT[Evidently<br/>rapports de dérive]
    DRIFT -.-> RETRAIN[Réentraînement] -.-> MLF
    DVC[(DVC + MinIO)] -.versionne.- PREP
```

| Composant | Rôle | Adresse locale |
|---|---|---|
| API FastAPI | prédiction, `/health`, `/model`, `/metrics`, `/admin/reload` | http://127.0.0.1:8000/docs |
| MLflow | suivi des expériences, Model Registry (alias `champion` / `challenger`) | http://127.0.0.1:5000 |
| PostgreSQL | base de MLflow | réseau Docker interne |
| MinIO (image Silo) | modèles MLflow et données DVC | http://127.0.0.1:9010 (API S3) |
| Prometheus | collecte des métriques, règles d'alerte | http://127.0.0.1:9090 |
| Grafana | tableau de bord *PredictMaint : API et modèle*, exploration des logs | http://127.0.0.1:3000 |
| Loki + Alloy | centralisation des logs de tous les conteneurs | via Grafana → Explore |

## Données

- **Source** : AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (S. Matzka, HTW Berlin), DOI 10.24432/C5HS5C.
- **Licence** : CC BY 4.0.
- **Volume** : 10 000 observations, 14 colonnes, 3,4 % de pannes.
- **Limites** : données synthétiques réalistes, une seule machine, pas d'horodatage ; pannes générées par des règles quasi déterministes, sauf les pannes d'usure (TWF) et aléatoires (RNF). Les données ne sont pas dans Git : elles sont téléchargées par le pipeline et versionnées par DVC.

## Prérequis

- Windows 10/11 avec WSL 2, macOS ou Linux
- Python 3.12
- Git
- Docker Desktop (ou Docker Engine + Compose v2)

## Installation

```bash
git clone https://github.com/byiheb-Mario/predictmaint-mlops.git
cd predictmaint-mlops

# Environnement Python
py -3.12 -m venv .venv            # Linux/macOS : python3.12 -m venv .venv
.venv\Scripts\Activate.ps1        # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Secrets : copier le modèle puis choisir ses mots de passe
cp .env.example .env              # Windows : copy .env.example .env
```

## Lancement

```bash
# 1. Infrastructure : PostgreSQL, MinIO, MLflow, API, Prometheus, Grafana, Loki, Alloy
docker compose build
docker compose up -d

# 2. Identifiants MinIO pour DVC (stockés localement, hors Git)
dvc remote modify --local minio access_key_id <MINIO_ROOT_USER>
dvc remote modify --local minio secret_access_key <MINIO_ROOT_PASSWORD>

# 3. Pipeline complet : donnée brute -> modèle enregistré, en une commande
dvc repro
dvc push

# 4. L'API a démarré sans modèle (réponse 503) : on lui fait charger le champion
curl -X POST http://127.0.0.1:8000/admin/reload
```

`dvc repro` enchaîne trois étapes définies dans `dvc.yaml` : `ingest` (téléchargement UCI avec tentatives et métadonnées), `prepare` (validation Pandera, feature engineering, séparation stratifiée), `train` (4 modèles, Optuna, MLflow, promotion du champion). Il ne relance que les étapes dont le code, les données ou les paramètres (`configs/params.yaml`) ont changé.

## Utilisation de l'API

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "type": "L", "air_temp_k": 302.5, "process_temp_k": 310.8,
  "rotational_speed_rpm": 1300, "torque_nm": 65.0, "tool_wear_min": 215
}'
```

Réponse : probabilité de panne, alerte (probabilité ≥ seuil), seuil, version et type du modèle. Les entrées hors plage physique sont rejetées avec une erreur 422 détaillée. Documentation interactive : http://127.0.0.1:8000/docs.

## Tests et qualité

```bash
ruff check .
pytest --cov=predictmaint --cov-report=term-missing
```

Les tests n'utilisent ni Internet, ni le serveur MLflow, ni Docker (faux modèles, MLflow dans un dossier temporaire). Les fonctions `main()` des scripts en ligne de commande sont exclues de la couverture : elles ne font qu'enchaîner des fonctions testées et sont exercées par `dvc repro` et les démonstrations.

## CI/CD

Workflow `.github/workflows/ci.yml`, déclenché à chaque Pull Request et à chaque push sur `main` :

1. **Qualité du code et tests** : Ruff, pytest, couverture minimale de 80 % (barrière bloquante).
2. **Image Docker** : construction, test de fumée (l'API démarre et répond 503 sans MLflow), puis publication sur `ghcr.io/byiheb-mario/predictmaint-api` (étiquettes `latest` et SHA du commit) après fusion dans `main`.

La branche `main` est protégée : fusion uniquement par Pull Request, CI verte obligatoire.

**Déploiement** : livraison continue jusqu'au registre d'images ; la mise à jour du service se fait en une commande (`docker compose pull api && docker compose up -d api`). Un runner GitHub auto-hébergé permettrait d'automatiser cette dernière étape (voir Perspectives).

## Démonstration

```bash
# Trafic de production simulé (scénarios : normal, ete, gamme, capteur)
python -m predictmaint.monitoring.simulate_traffic --n 300
python -m predictmaint.monitoring.simulate_traffic --n 1200 --scenario capteur   # déclenche les alertes

# Rapports de dérive Evidently (HTML + résumé JSON dans reports/drift/)
python -m predictmaint.monitoring.drift --scenario capteur

# Effet de chaque scénario sur la performance réelle (dont le concept drift « usure »)
python -m predictmaint.monitoring.performance

# Réentraînement après dérive de concept : nouveau modèle promu s'il bat le champion
python -m predictmaint.monitoring.retrain
curl -X POST http://127.0.0.1:8000/admin/reload

# Rollback vers une version antérieure, sans redéploiement
python -m predictmaint.monitoring.rollback --version 1
```

## Principaux résultats

**Modèles** (validation, jeu de test pour le retenu) : naïf PR-AUC 0,03 ; régression logistique 0,37 ; LightGBM 0,84 ; **Random Forest 0,85**, retenu. Sur le test : PR-AUC 0,94, rappel 0,90, précision 0,77 (objectifs : rappel ≥ 0,80, précision ≥ 0,50). Latence p95 de l'API ≈ 100 ms (objectif < 200 ms).

**Dérive** (champion évalué sur le jeu de test transformé, étiquettes connues) :

| Scénario | Alerte de dérive | Rappel | Précision | PR-AUC |
|---|---|---|---|---|
| normal | non | 0,90 | 0,77 | 0,94 |
| été (+5 K) | oui | 0,88 | 0,85 | 0,91 |
| changement de gamme | non | 0,86 | 0,79 | 0,93 |
| capteur de couple défectueux | oui | 0,82 | 0,18 | 0,48 |
| usure précoce (concept drift) | non | 0,39 | 0,77 | 0,50 |

Une dérive des entrées ne prouve pas une baisse de performance (scénario été), et une baisse de performance peut survenir sans aucune dérive des entrées (scénario usure). Le réentraînement n'est donc déclenché que sur une baisse de performance mesurée avec des étiquettes à jour ; une dérive due à un capteur défectueux se corrige sur le capteur, pas sur le modèle.

## Structure du dépôt

```
configs/params.yaml           paramètres du pipeline (suivis par DVC)
dvc.yaml, dvc.lock            pipeline et empreintes des données
src/predictmaint/
  ingestion/                  extraction UCI avec tentatives et métadonnées
  preprocessing/              schéma Pandera, feature engineering, séparation
  training/                   modèles, Optuna, MLflow, Registry
  evaluation/                 métriques et choix du seuil
  serving/                    API FastAPI, chargement du modèle, métriques Prometheus
  monitoring/                 simulateur, scénarios, dérive, performance, réentraînement, rollback
  logging_config.py           logs JSON avec request_id
tests/                        tests unitaires et d'intégration (pytest)
notebooks/                    analyse exploratoire et analyse des erreurs
monitoring/                   configurations Prometheus, Grafana, Alloy
docker/                       image MLflow, initialisation des buckets
reports/drift/                résumés JSON des contrôles de dérive
```

## Choix et compromis

- **MinIO remplacé par Silo** (`pgsty/silo`) : fork compatible de MinIO, les images officielles ayant été retirées de Docker Hub en 2026.
- **Stockage S3 exposé sur le port 9010** : le port 9000 était déjà occupé sur le poste de développement.
- **Pas de runner GitHub auto-hébergé** : le dépôt étant public, exécuter des workflows sur le poste personnel présentait un risque ; le déploiement final reste manuel, en une commande.
- **Seuil de décision** choisi sur la validation (maximum du F2), car une panne manquée coûte plus cher qu'une fausse alerte.

## Perspectives

Déploiement continu par runner auto-hébergé ou sur le cloud ; explicabilité des prédictions (SHAP) ; authentification de `/admin/reload` ; réentraînement automatique déclenché par une baisse de performance ; prédiction du mode de panne.

## Licence

Code sous licence MIT. Données AI4I 2020 sous licence CC BY 4.0 (UCI Machine Learning Repository).
