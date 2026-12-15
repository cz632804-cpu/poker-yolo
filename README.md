# Poker YOLO — Reconnaissance automatique des cartes à jouer

Mini-projet de Vision par Ordinateur — EPF, année 2026–2027.

**Objectif :** développer un système capable de détecter et reconnaître les 52 cartes d'un jeu standard avec YOLO11, puis d'identifier les combinaisons de poker à partir de cinq cartes.

**Problématique :** Peut-on reconnaître automatiquement des cartes à jouer et analyser une main de poker sur des images jamais vues par le modèle ?

## 1. Technologies utilisées

- Python 3.14 (environnement de développement initial)
- Ultralytics YOLO11n
- PyTorch
- OpenCV
- NumPy
- PyYAML
- Git et GitHub

Le projet peut fonctionner sur CPU. Un GPU NVIDIA compatible CUDA est recommandé pour l'entraînement.

## 2. Organisation du projet

```text
poker-yolo/
├── data/
│   ├── training/             # Dataset public Roboflow
│   └── production/           # Données de test indépendantes
├── models/                   # Poids des modèles
├── src/
│   ├── train.py              # Entraînement YOLO
│   ├── detect.py             # Détection des cartes
│   ├── poker_rules.py        # Analyse des mains de poker
│   ├── evaluate.py           # Évaluation sur données indépendantes
│   └── check_dataset.py      # Vérification du dataset
├── tests/
│   └── test_poker_rules.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 3. Installation

### 3.1 Cloner le projet

```bash
git clone https://github.com/cz632804-cpu/poker-yolo.git
cd poker-yolo
```

### 3.2 Créer un environnement virtuel

Sous Windows :

```bash
python -m venv .venv
```

Installer les dépendances :

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Chaque membre du groupe doit créer son propre environnement virtuel.

Le dossier `.venv/` n'est pas partagé sur GitHub.

### 3.3 Utilisation du GPU

Pour entraîner YOLO sur GPU NVIDIA, installer une version de PyTorch compatible avec la configuration CUDA de l'ordinateur.

Installation utilisée sur la machine de développement initiale :

```bash
.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Vérifier la disponibilité du GPU :

```bash
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"
```

`True` indique que CUDA est accessible à PyTorch.

Les autres membres peuvent utiliser une version compatible avec leur propre ordinateur.

## 4. Dataset d'entraînement

Nous utilisons le dataset public suivant :

**Playing Cards — Augmented Startups (Roboflow Universe)**

https://universe.roboflow.com/augmented-startups/playing-cards-ow27d/dataset/4

- Version : v4
- Format : YOLOv8 Object Detection
- Nombre de classes : 52
- Images locales recensées : 24 233
- Entraînement : 21 203 images
- Validation : 2 020 images
- Test public : 1 010 images

Les droits de réutilisation et les conditions du dataset doivent être vérifiés avant toute redistribution.

### 4.1 Télécharger le dataset

1. Ouvrir le lien Roboflow.
2. Choisir la version 4.
3. Cliquer sur **Download Dataset**.
4. Sélectionner le format **YOLOv8**.
5. Télécharger le fichier ZIP.
6. Extraire les fichiers dans `data/training/`.

Structure attendue :

```text
data/training/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 4.2 Configurer data.yaml

Le fichier `data.yaml` est propre à chaque installation locale.

Adapter le chemin `path` à l'emplacement réel du projet, par exemple :

```yaml
path: E:/poker-yolo/data/training
train: train/images
val: valid/images
test: test/images
```

Conserver les 52 noms de classes déjà présents dans le fichier original.

Vérifier ensuite :

```bash
.venv/Scripts/python.exe -m src.check_dataset
```

Les trois répertoires d'images doivent être trouvés.

**Important :** le dataset est exclu de GitHub en raison de sa taille. Chaque membre doit télécharger la même version depuis Roboflow.

## 5. Entraînement du modèle

Avant l'entraînement, vérifier que les annotations et la configuration du dataset sont correctes.

### Test rapide du fonctionnement

```bash
.venv/Scripts/python.exe -m src.train --epochs 1 --batch 8
```

### Entraînement complet

Exemple de commande, à adapter après les premiers essais :

```bash
.venv/Scripts/python.exe -m src.train --epochs 50 --batch 8
```

Le modèle utilisé est YOLO11n, initialisé à partir de poids pré-entraînés.

Les résultats sont enregistrés dans `runs/`, notamment :

```text
runs/
└── cards/
    ├── weights/
    │   ├── best.pt
    │   └── last.pt
    ├── results.csv
    └── results.png
```

Le nom du répertoire peut varier si plusieurs entraînements sont lancés.

**Attention :** les poids des modèles ne sont pas inclus dans le dépôt GitHub. Un membre peut entraîner son propre modèle ou récupérer les poids partagés par le groupe.

## 6. Détection des cartes

Une fois un modèle entraîné et ses poids disponibles :

```bash
.venv/Scripts/python.exe -m src.detect --model runs/cards/weights/best.pt --image data/production/images/photo001.jpg
```

Le programme détecte les cartes, affiche leurs classes et leurs scores de confiance, puis enregistre une image annotée dans `results/`.

Si exactement cinq cartes sont détectées et que leurs étiquettes sont reconnues, le programme tente également d'identifier la combinaison de poker correspondante.

## 7. Dataset de production et évaluation

Le dataset de production est **strictement indépendant du dataset d'entraînement**.

Il sert à mesurer les performances du modèle dans des conditions réelles, sur des images qu'il n'a jamais vues.

Nous prévoyons de prendre des photographies de cartes à jouer avec un téléphone, en variant :

- L'éclairage
- L'orientation des cartes
- La distance de la caméra
- Les arrière-plans
- Les chevauchements entre les cartes

Les images de production sont conservées dans :

```text
data/production/images/
```

Les réponses correctes sont consignées dans :

```text
data/production/ground_truth.csv
```

Un exemple est fourni dans :

```text
data/production/ground_truth.example.csv
```

### Lancer l'évaluation

```bash
.venv/Scripts/python.exe -m src.evaluate --model runs/cards/weights/best.pt
```

Indicateurs prévus :

- Exactitude de la reconnaissance de l'ensemble des cartes visibles
- Exactitude de l'identification des combinaisons de cinq cartes
- Analyse des erreurs de reconnaissance

Les mesures de précision, rappel et mAP sur les données de production nécessiteraient également des annotations indépendantes des boîtes de détection.

**Règle essentielle :** ne jamais utiliser les photos de production pour entraîner le modèle, choisir des hyperparamètres ou sélectionner le meilleur modèle.

Les images issues d'une même séance de prise de vue ne doivent pas être réparties entre entraînement et production.

## 8. Partage des fichiers entre membres

Pour éviter de surcharger le dépôt GitHub :

| Élément | Où le récupérer ? |
|---|---|
| Code Python | GitHub |
| Environnement Python | Création locale avec `venv` |
| Dépendances | `requirements.txt` |
| Dataset d'entraînement | Roboflow, version 4 |
| Poids `best.pt` | Partage par le groupe après entraînement |
| Images de production | Dossier partagé du groupe |
| Résultats expérimentaux | À documenter et partager après les tests |

Les poids peuvent être distribués par GitHub Releases ou par un espace de stockage partagé. Le lien sera ajouté lorsque le modèle sera disponible.

Ne pas publier de clés API, de données personnelles ou de photos de personnes identifiables sans consentement.

## 9. Travail collaboratif avec Git

La branche `main` contient la version stable du projet.

Chaque fonctionnalité peut être développée sur une branche dédiée :

```text
main
├── feat/yolo-training
├── feat/card-detection
├── feat/poker-rules
└── feat/evaluation
```

Exemple :

```bash
git switch main
git pull origin main
git switch -c feat/card-detection
```

Après modification :

```bash
git add .
git commit -m "feat: improve card detection"
git push -u origin feat/card-detection
```

Créer ensuite une Pull Request vers `main`.

Avant chaque commit, vérifier :

```bash
git status
```

Les datasets, environnements virtuels, poids de modèles et résultats volumineux ne doivent pas être ajoutés au dépôt.

## 10. Tests

Les règles de poker disposent de tests unitaires :

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Ces tests vérifient la logique de classification des mains, indépendamment de la qualité des prédictions de YOLO.

## 11. État d'avancement

- [x] Création du projet et du dépôt GitHub
- [x] Configuration de l'environnement Python et CUDA sur la machine initiale
- [x] Téléchargement et vérification des chemins du dataset
- [x] Création de la structure du code
- [ ] Vérification complète des annotations
- [ ] Entraînement et comparaison des modèles
- [ ] Préparation du dataset de production indépendant
- [ ] Évaluation quantitative
- [ ] Analyse critique des erreurs
- [ ] Démonstration et présentation finale

Les fonctionnalités présentes dans le code constituent une base de développement. Les performances réelles ne sont pas encore établies.

## 12. Présentation finale

Module : **MSMIN5IN58 — Vision par Ordinateur**

Date : **5 janvier 2027**

Format : **10 minutes de présentation + 5 minutes de questions**.

Livrables : code Python et présentation.

Le projet devra présenter la problématique, les données, la méthodologie, les résultats obtenus sur des données indépendantes et une analyse critique des limites du modèle.
