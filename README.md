# 🌿 TomateScan — Identification des maladies de la tomate

**Projet intégrateur Deep Learning · Master SDIA · ENSET Mohammedia · 2026–2027**  
**Sujet 6 :** Reconnaissance de maladies végétales · **Encadrante :** Pr. Asmae Ouhmida

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.16.0-D00000?logo=keras&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-interface-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-historique-003B57?logo=sqlite&logoColor=white)

## Sommaire

- [Contexte et objectifs](#contexte-et-objectifs)
- [Architecture](#architecture)
- [Données et méthodologie](#données-et-méthodologie)
- [Résultats expérimentaux](#résultats-expérimentaux)
- [Installation et lancement](#installation-et-lancement)
- [API](#api)
- [Tests et démonstration](#tests-et-démonstration)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Limites et perspectives](#limites-et-perspectives)
- [Références et crédits](#références-et-crédits)

## Contexte et objectifs

L'identification visuelle des maladies de la tomate est difficile lorsque plusieurs symptômes se ressemblent. TomateScan est un prototype pédagogique qui transforme une image de feuille en une suggestion de classe, accompagnée des probabilités, d'une carte d'attention Grad-CAM et de conseils généraux.

Le système reconnaît **dix états de la tomate**, dont neuf catégories de maladie ou de ravageur et une feuille saine. Il vise une utilisation simple sur ordinateur, sans exiger de connaissances en Deep Learning.

Fonctionnalités de l'API :
- Validation des images JPEG, PNG ou WEBP et prétraitement identique à l'entraînement.
- Classification par MobileNetV2, classe la plus probable, score et top 3.
- Carte Grad-CAM facultative ; recommandations statiques adaptées à la classe.
- Avertissement de confiance faible ; historique persistant SQLite.
- Documentation interactive OpenAPI/Swagger.

L'interface Streamlit développée dans le dépôt initial du projet ajoute la capture par caméra, l'import d'image, la visualisation des résultats et l'export PDF/CSV. Elle est à intégrer dans le dépôt commun si le dossier `interface/` n'y figure pas encore (voir la section de démonstration).

> **Important :** une prédiction de ce prototype ne remplace pas l'avis d'un technicien agricole. Le score de confiance du réseau n'est pas une probabilité de diagnostic garanti.

## Architecture

### Architecture applicative

Le modèle reste côté serveur ; aucun réentraînement n'est nécessaire pour une prédiction. L'interface (lorsqu'elle est intégrée) consomme l'API via HTTP. Swagger permet de tester l'API indépendamment de l'interface.

```mermaid
flowchart LR
    U["Utilisateur<br/>Photo de feuille"] --> UI["Streamlit<br/>Fichier ou caméra"]
    U --> SW["Swagger /docs<br/>Client HTTP"]
    UI -->|"POST /predict<br/>multipart/form-data"| API["FastAPI<br/>backend/app.py"]
    SW --> API
    API --> VALID["Validation<br/>format, dimensions, taille"]
    VALID --> PRE["Prétraitement shared<br/>RGB · 160 × 160 · [-1,1]"]
    PRE --> MODEL["MobileNetV2<br/>best_model.keras"]
    MODEL --> POST["Top 3 · seuil 0,80<br/>Grad-CAM optionnel"]
    POST --> API
    API <-->|"Écriture / lecture"| DB[("SQLite<br/>historique.db")]
    META["model_info.json<br/>classes et métriques"] --> API
    API -->|"JSON · carte PNG base64"| UI
    API --> SW
    UI --> OUT["Affichage · recommandations<br/>exports PDF / CSV"]
```

| Composant | Rôle |
|---|---|
| `backend/app.py` | Cycle de vie FastAPI, chargement et préchauffage du modèle, prédiction, Grad-CAM, historique |
| `backend/preprocessing.py` | Contrôle de l'image, orientation EXIF, conversion RGB, redimensionnement et normalisation |
| `models/best_model.keras` | Réseau entraîné, chargé une seule fois au démarrage |
| `models/model_info.json` | Ordre des classes, métriques, taille d'entrée et seuil de confiance |
| `interface/main.py` | Client Streamlit du dépôt initial ; à intégrer s'il est absent |
| SQLite | Métadonnées des prédictions uniquement : date, nom du fichier, classe, confiance, fiabilité et durée |
| Notebook / résultats | Entraînement et validation expérimentale hors du chemin d'inférence |

### Architecture du réseau

```mermaid
flowchart LR
    A["Image RGB<br/>160 × 160 × 3"] --> B["MobileNetV2<br/>pré-entraîné ImageNet"]
    B --> C["Global Average Pooling"]
    C --> D["Dropout 0,30"]
    D --> E["Dense 10<br/>Softmax"]
    E --> F["10 probabilités"]
    B -. "out_relu" .-> G["Grad-CAM"]
    E -. "score pré-softmax" .-> G
    G --> H["Carte de chaleur"]
```

**2 270 794 paramètres** · Normalisation `pixels / 127.5 - 1` · Une seule classe prédite parmi dix. Grad-CAM utilise les cartes de la couche `out_relu` et le gradient du score pré-softmax ; la carte indique les zones influentes, pas la localisation certaine d'une maladie.

Les classes et leur ordre exact sont conservés dans [model_info.json](models/model_info.json) : tache bactérienne, alternariose, mildiou, cladosporiose, septoriose, acariens, corynesporiose, virus de l'enroulement jaune (TYLCV), virus de la mosaïque, feuille saine.

## Données et méthodologie

| Base | Entraînement | Validation | Test | Total |
|---|---:|---:|---:|---:|
| PlantVillage (fond uni / laboratoire) | 12 666 | 2 733 | 2 761 | 18 160 |
| PlantDoc (photos réelles) | 571 | 100 | 69 | 740 |

![Exemples des données PlantVillage et PlantDoc](results/exemples_donnees.png)

Le notebook [entrainement_evaluation.ipynb](notebooks/entrainement_evaluation.ipynb) documente le protocole :

1. Définition des dix classes communes ou disponibles dans les deux bases.
2. Découpage PlantVillage stratifié par classe et groupé par feuille (environ 70/15/15), à partir du fichier `leaf-map.json` et d'un regroupement heuristique des prises de vue lorsque l'identifiant n'est pas connu. Le notebook vérifie qu'un groupe ne traverse pas plusieurs jeux ; l'heuristique ne garantit pas la détection de tous les doublons.
3. Conservation du test officiel PlantDoc et séparation d'environ 15 % de son entraînement pour validation.
4. Prétraitement partagé ; augmentation (rotations, retournements, zoom, luminosité) uniquement durant l'entraînement du modèle amélioré.
5. Comparaison d'un CNN entraîné de zéro, de MobileNetV2 adapté à PlantVillage seul et de MobileNetV2 poursuivi sur un mélange intégrant les images d'entraînement PlantDoc (suréchantillonnées six fois).
6. Sélection du modèle sur la moyenne des macro-F1 des deux validations, puis mesure sur les jeux de test. Graine 42 et lot de 32 ; le test ne doit jamais servir à ajuster le modèle.

Sources du découpage : [répartition](results/repartition_donnees.csv) et [manifest](results/decoupage.csv). Les bases complètes ne sont pas distribuées avec ce dépôt.

## Résultats expérimentaux

Les chiffres ci-dessous sont les **résultats archivés du notebook**, non des scores calculés pour ce README. Les précisions/rappels/F1 sont des moyennes macro sur les classes présentes dans le test concerné.

| Modèle | Accuracy labo | F1 labo | Accuracy terrain | F1 terrain | Top-3 terrain | Score validation |
|---|---:|---:|---:|---:|---:|---:|
| CNN de référence | 94,64 % | 94,04 % | 14,49 % | 12,13 % | 49,28 % | 0,5459 |
| MobileNetV2 — PlantVillage seul | 92,86 % | 90,59 % | 34,78 % | 27,51 % | 60,87 % | 0,5415 |
| **MobileNetV2 + photos réelles** | **94,60 %** | **93,23 %** | **52,17 %** | **52,77 %** | **78,26 %** | **0,6910** |

### Modèle final : détail des tests

| Indicateur | PlantVillage (2 761) | PlantDoc (69) |
|---|---:|---:|
| Accuracy | 94,60 % | 52,17 % |
| Précision macro | 93,95 % | 62,61 % |
| Rappel macro | 92,87 % | 51,26 % |
| F1 macro | 93,23 % | 52,77 % |
| Accuracy top-3 | 99,06 % | 78,26 % |

Le modèle retenu améliore l'accuracy terrain de **17,39 points** par rapport à MobileNetV2 entraîné seulement sur PlantVillage. Il ne surpasse pas le CNN de référence sur l'accuracy laboratoire. Le changement de domaine reste important : **42,43 points** d'écart entre les tests laboratoire et terrain. Le test terrain ne compte que 69 images (36 bonnes classifications), sans acariens ni corynesporiose ; ses résultats ne démontrent pas une généralisation à toutes les cultures.

La latence archivée du modèle final est de **85,77 ms** par appel `model.predict` sur un exemple, moyenne de 20 répétitions après préchauffage dans le notebook. Elle n'inclut pas toute la latence HTTP, Grad-CAM ou stockage et dépend du matériel.

### Courbes et matrices de confusion

<details open>
<summary><strong>Courbes d'apprentissage</strong></summary>

![Courbes d'apprentissage](results/courbes_apprentissage.png)

</details>
<details open>
<summary><strong>Test en laboratoire</strong></summary>

![Matrice de confusion PlantVillage](results/confusion_matrix.png)

</details>
<details open>
<summary><strong>Test sur photos réelles</strong></summary>

![Matrice de confusion PlantDoc](results/confusion_matrix_photos_reelles.png)

</details>

### Seuil de confiance

Le seuil de 0,80 est étudié sur la validation, pas sur le test. Sur PlantDoc validation, 39 % des images atteignent ce seuil et l'accuracy de ce sous-ensemble est 61,5 %. Sur PlantVillage validation : 93,8 % de couverture et 97,1 % d'accuracy conditionnelle. Ce seuil déclenche un avertissement ; il ne constitue ni une calibration statistique ni un filtre hors domaine.

Détails : [comparaison](results/comparison.csv) · [rapport laboratoire](results/rapport_classes_laboratoire.csv) · [rapport terrain](results/rapport_classes_photos_reelles.csv) · [seuils](results/seuil_confiance.csv).

## Installation et lancement

### Prérequis

- Git, Python 3.13 (version ciblée par `.python-version`) et [uv](https://docs.astral.sh/uv/) pour exploiter le fichier de verrouillage.
- Un environnement compatible avec les roues TensorFlow/Keras correspondantes. Le GPU n'est pas requis pour lancer l'inférence.
- Le modèle est inclus sous `models/` ; inutile de télécharger les données ou réentraîner pour une démonstration.

Sous Windows (PowerShell) :

```powershell
git clone https://github.com/RyanTk03/plant-disease-identification.git
Set-Location plant-disease-identification
uv python install 3.13
uv sync --locked
```

Si `uv` n'est pas installé, voir [installation officielle](https://docs.astral.sh/uv/getting-started/installation/). Alternative si Python 3.13 est déjà disponible : créer un environnement virtuel et installer `backend/requirements.txt` ; ce fichier comporte des versions minimales, contrairement à `uv.lock`.

### Terminal 1 — API FastAPI

Depuis la racine du dépôt :

```powershell
uv run --locked uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

- Swagger : [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Santé : [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

Attendre `"modele_charge": true` et `"status": "ok"` dans la réponse de santé avant de continuer.

### Terminal 2 — Streamlit

Nécessite le dossier `interface/` provenant du dépôt initial, intégré au dépôt commun.

```powershell
Set-Location interface
$env:API_URL = 'http://127.0.0.1:8000'
uv run --locked streamlit run main.py --server.address 127.0.0.1 --server.port 8501
```

Application : [http://127.0.0.1:8501](http://127.0.0.1:8501). Si l'interface est absente, Swagger fonctionne seul ; ne pas lancer le `main.py` de la racine, qui est un simple point d'entrée de démonstration.

Par défaut, l'historique est stocké dans `backend/historique.db`. La variable `HISTORIQUE_DB` permet d'utiliser un chemin externe (dossier parent existant). Ne pas versionner les bases locales.

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | État du serveur et disponibilité du modèle |
| GET | `/model-info` | Architecture, classes, métriques, limitations |
| POST | `/predict?gradcam=true` | Image multipart, champ `file` ; Grad-CAM optionnel |
| GET | `/history?limite=100` | Métadonnées des dernières prédictions (1 à 1000) |
| DELETE | `/history` | Effacement de tout l'historique local |

Exemple après intégration des images d'essai :

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
curl.exe -F "file=@samples/exemple_1.jpg" "http://127.0.0.1:8000/predict?gradcam=true"
Invoke-RestMethod http://127.0.0.1:8000/history
```

La classification renvoie notamment `classe_id`, `classe`, `confiance`, `fiable`, `top_3`, `probabilites`, `recommandations`, `temps_ms` et éventuellement `gradcam_png`. Le serveur contrôle le contenu réel de l'image, le format autorisé, le côté minimal de 32 px et le maximum de 40 millions de pixels. Erreurs attendues : 400 image invalide, 413 fichier >10 Mio, 422 fichier absent, 503 modèle non chargé.

## Tests et démonstration

### Validation locale

Depuis la racine, après intégration de `samples/` :

```powershell
uv run --locked pytest tests -v
```

La suite [test_api.py](tests/test_api.py) couvre santé, métadonnées, Swagger, formats, top-3, Grad-CAM, historique, prétraitement, taille maximale, erreurs et modèle indisponible. Elle utilise une base SQLite temporaire distincte. Dans le dépôt initial, plusieurs tests utilisent `samples/exemple_*.jpg` ; ce dossier est indispensable pour la validation complète. Les tests ne doivent pas être annoncés comme réussis avant un nouveau passage sur le dépôt commun.

### Parcours conseillé pour la soutenance

1. Lancer l'API et l'interface, vérifier la santé et afficher les métriques.
2. Charger une feuille de laboratoire et une feuille saine.
3. Charger une photo terrain et examiner le top-3, le score et la carte Grad-CAM.
4. Montrer une erreur de classification avec avertissement de faible confiance : l'exemple 4 (tache bactérienne dans PlantDoc) est présenté comme alternariose à environ 46 % dans la démonstration initiale.
5. Consulter l'historique, exporter PDF/CSV ; redémarrer l'API pour vérifier que l'historique persiste.
6. Tester un fichier invalide et une indisponibilité de l'API.

Les fichiers `demo.mp4`, `rapport.pdf`, `rapport.docx` et `presentation.pptx` existent dans le [dépôt initial de BoussaidMohamedAmine](https://github.com/BoussaidMohamedAmine/Plant_disease_recognition/tree/2adcad4). Intégrer les versions relues par l'équipe, compléter les noms sur le rapport et la présentation, puis enregistrer une démonstration de la version effectivement livrée si nécessaire.

## Organisation du dépôt

```text
plant-disease-identification/
├── backend/
│   ├── app.py
│   ├── preprocessing.py
│   └── requirements.txt
├── models/
│   ├── best_model.keras
│   └── model_info.json
├── notebooks/
│   └── entrainement_evaluation.ipynb
├── results/                 # CSV, courbes, matrices, découpage
├── tests/
│   └── test_api.py
├── pyproject.toml
├── uv.lock
├── .python-version
└── README.md

À intégrer depuis la version initiale si absents :
interface/                  # UI Streamlit, configuration et visuels
samples/                    # images de démonstration et fichier invalide
rapport.pdf, rapport.docx, presentation.pptx, demo.mp4
```

### Reproduire l'entraînement (facultatif)

Le modèle déjà sauvegardé suffit pour l'application. Pour reproduire une expérience, récupérer les sources originales dans un répertoire séparé, conserver les révisions exactes et utiliser une copie de travail (le notebook réécrit les artefacts de `models/` et `results/`).

```powershell
# Depuis la racine de la copie de travail
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git ../PlantVillage-Dataset
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git ../PlantDoc-Dataset
$env:PLANTVILLAGE = (Resolve-Path ../PlantVillage-Dataset).Path
$env:PLANTDOC = (Resolve-Path ../PlantDoc-Dataset).Path
uv run --locked jupyter notebook notebooks/entrainement_evaluation.ipynb
```

Vérifier les révisions et les arborescences des bases dans le notebook avant exécution ; un nouveau téléchargement peut différer de l'expérience archivée.

## Limites et perspectives

- Prototype mono-plante et mono-classe : toute image, même hors domaine, peut recevoir une des dix classes. Pas de détecteur de plante inconnue.
- Petit test terrain ; aucune évaluation terrain des acariens ni de la corynesporiose. Une validation indépendante plus large serait nécessaire.
- Seuil de confiance non calibré ; les recommandations sont prédéfinies et ne constituent pas des prescriptions.
- L'API est conçue pour une démonstration locale : pas d'authentification ni d'isolation multi-utilisateur de l'historique. Ne pas publier directement `/history` (lecture et suppression) sur Internet. Pour un déploiement public : authentification, stockage isolé, HTTPS, limites de requête, gestion des dépendances et des journaux.
- Préserver le modèle et les résultats archivés ; ne pas modifier les chiffres sans une nouvelle évaluation documentée.

## Références et crédits

- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) — données de feuilles sur fond uni.
- [PlantDoc Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) — images en conditions réelles.
- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- [Dépôt initial / TomateScan](https://github.com/BoussaidMohamedAmine/Plant_disease_recognition/tree/2adcad4), source des fichiers de démonstration et de l'interface.
- Conserver les attributions de la version initiale et vérifier les licences d'origine avant toute redistribution d'images ou mise en production. Les résultats et graphiques de ce README proviennent des artefacts versionnés du projet.

**État de vérification documentaire :** audit de `main` au commit [c1699bd](https://github.com/RyanTk03/plant-disease-identification/commit/c1699bd42ff1052daaadbc2fdc8d7a33376d2cd5). Le backend, le modèle, le notebook, les résultats et les tests correspondent aux mêmes blobs Git du dépôt initial. La validation de bout en bout du dépôt commun (interface et images intégrées, tests et navigateur) reste à effectuer. Aucun score n'a été recalculé pour ce document.

## Validation technique
22/22 tests API réussis sous Windows, Python 3.13.14, en 74,70 secondes.


## 🎬 Démonstration vidéo

https://github.com/user-attachments/assets/c5ee5ddf-bceb-4fe8-a475-54203b1187d5

La vidéo présente la prédiction, les cartes Grad-CAM, les recommandations, l'export PDF et la gestion des erreurs.
