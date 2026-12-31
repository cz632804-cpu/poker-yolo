# Poker YOLO — Reconnaissance automatique des cartes à jouer

Mini-projet de Vision par Ordinateur — EPF, année 2026–2027.

**Objectif :** développer un système capable de détecter et reconnaître les 52 cartes d'un jeu standard avec YOLO11, puis d'identifier les combinaisons de poker à partir de cinq cartes.

**Problématique :** Peut-on reconnaître automatiquement des cartes à jouer et analyser une main de poker sur des images jamais vues par le modèle ?

[Résultats finaux et protocole](#7-résultats-finaux-et-évaluation) · [Webcam](#61-démonstration-avec-la-webcam) · [Tests](#10-tests)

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
│   └── production/           # Anciennes photos de développement
├── models/                   # Poids des modèles
├── src/
│   ├── webcam.py             # Caméra et vidéo
│   ├── tracking.py           # Suivi et votes
│   ├── postprocess.py        # Association des indices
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
.venv/Scripts/python.exe -m src.detect --model runs/cards/weights/best.pt --image data/production/images/test_01.jpg
```

Le programme détecte les cartes, affiche leurs classes et leurs scores de confiance, puis enregistre une image annotée dans `results/`.

Si exactement cinq cartes sont détectées et que leurs étiquettes sont reconnues, le programme tente également d'identifier la combinaison de poker correspondante.

### 6.1 Démonstration avec la webcam

Depuis la racine du projet dans PowerShell, utiliser le Python de la section 3.
Installer les dépendances de `requirements.txt` avec OpenCV **avec interface graphique**.
Ultralytics installe aussi NumPy et PyTorch. Pour `--device 0`, vérifier que
`torch.cuda.is_available()` renvoie `True`. Pour le CPU, utiliser `--device cpu`.

Récupérer auprès du groupe le fichier `best.pt` de la session **cards_30epochs**
et le placer dans `runs/detect/runs/cards_30epochs/weights/`. Le modèle précédent
reste dans `runs/cards/weights/`. Aucun jeu de données ni entraînement à lancer pour la webcam.

```powershell
.\.venv\Scripts\python.exe -m src.webcam --camera 0 --device 0 --conf 0.4 --imgsz 640
.\.venv\Scripts\python.exe -m src.webcam --camera 1 --model runs/cards/weights/best.pt --device cpu
.\.venv\Scripts\python.exe -m src.webcam --video ".\demo.mp4" --device 0
.\.venv\Scripts\python.exe -m src.webcam --video ".\demo.mp4" --headless --max-frames 90 --save-every 15
```

Remplacer `demo.mp4` par une vidéo locale. Le lecteur traite toutes les images à la vitesse
de calcul. Sans `--device`, Ultralytics choisit le périphérique. En cas d’échec sous Windows,
autoriser la caméra pour les applications de bureau, fermer les applications qui la mobilisent
et essayer l’index 1. Placer la caméra au-dessus d’une surface mate sombre, éclairer uniformément
et garder les indices visibles. Commencer par cinq cartes séparées.

| Touche dans la fenêtre | Action |
|---|---|
| `s` | Sauvegarder la vue brute, la vue annotée et le JSON |
| `r` | Effacer les pistes et les votes avant la prochaine image |
| `q` | Quitter et libérer la caméra |

Chaque sauvegarde crée `results/webcam/<identifiant>/` avec `frame.png`, `annotated.png`
et `predictions.json`. Le JSON contient les prédictions brutes, les décisions dans
`postprocessed`, les pistes et votes dans `stable`, les paramètres et la date. Le statut
reste `unverified`. Aucune image enregistrée par défaut. Les FPS mesurent le débit de la boucle.
La durée en ms couvre l’inférence, le traitement spatial et le suivi, hors capture et affichage.

### Du coin détecté à la main stabilisée

YOLO localise les indices. Les contours des cartes isolées permettent de rapprocher deux
coins opposés. En cas de conflit, une seconde inférence locale peut confirmer la classe.
Pour un éventail, deux indices de même classe doivent aussi avoir des dimensions et une
distance compatibles, une surface reliée, une correspondance unique et une corrélation
d’au moins 0,80 après rotation de 180°. Aucun tri pour limiter le résultat à cinq cartes.

Le suivi associe les positions une à une et lisse les cadres. Trois votes sur cinq observations
confirment une classe (confiance minimale 0,40). Deux votes peuvent maintenir une identité
déjà confirmée si la classe actuelle concorde. Les classes concurrentes au même endroit
ne reçoivent aucun vote valide. Une absence ne vote pas.

| État | Interprétation |
|---|---|
| LIVE | Cinq cartes distinctes confirmées dans cette image |
| TEMPORARILY LOST | Carte absente, dernière main datée et signalée comme historique |
| UNCERTAIN | Détection insuffisante ou conflit, aucune main courante |
| PAUSED | Espace fige ou reprend la vue, les cadres et le résultat |
| LOCKED | L verrouille ou libère un résultat historique, les cadres restent actuels |

Après une pause de la caméra, le suivi repart à zéro. La vidéo reprend au point d’arrêt.
R efface aussi le verrouillage. Le JSON sépare les résultats de la trame (`stable`) et la
copie historique (`locked_snapshot`). Un verrouillage manuel dure jusqu’à L ou R.

```powershell
.\.venv\Scripts\python.exe -m src.webcam --device 0 --window 5 --quorum 3 --gate 0.9 --max-misses 4 --timeout 0.6 --hold 0.35
.\.venv\Scripts\python.exe -m src.webcam --device 0 --debug --trace
```

Le rayon d’association est exprimé en diagonales du cadre. Une piste expire après quatre
absences ou 0,6 s et l’historique automatique reste visible au maximum 0,35 s.
Le mode debug affiche les trois étapes. Le mode trace écrit une ligne JSON par image
traitée dans un nouveau `results/webcam/<id>/frames.jsonl`, sans pixels. Limiter les sessions
longues avec `--max-frames`. Pour documenter une erreur, figer avec Espace et sauvegarder avec S.

Lors des essais préliminaires sur `test_04.jpg`, le modèle à 30 époques a classé le roi de trèfle comme as de trèfle
(0,543). La fusion concerne les deux coins de l’as visible. Dans la vidéo simulée, les
classes KC et AC se superposent parfois au même endroit. Les votes ne résolvent pas une
erreur systématique du modèle. Une version antérieure avec diagnostic a traité 150 images de caméra
à 25,34 images/s (12,69 ms de traitement moyen), sans roi détecté ni vérité terrain.

### Stabilisation sur les 52 classes et collecte des incidents

```powershell
.\.venv\Scripts\python.exe -m src.webcam --device 0 --blur-threshold 25 --switch-margin 0.15 --debug
.\.venv\Scripts\python.exe -m src.webcam --device 0 --trace --events --event-frames 3 --event-cooldown 2 --event-limit 12 --trace-mb 64
```

Le score de netteté prend la plus faible variance des dérivées secondes horizontale et
verticale, puis la médiane des coins détectés. Sans détection, il utilise toute l’image.
Sous le seuil, les votes sont suspendus et aucune main LIVE ne peut être annoncée.
Le seuil 25 est une valeur initiale. Vérifier le score sous son éclairage avec `--debug`.
La valeur 0 désactive le filtre. Le bruit, les contours du décor et le flou local
peuvent fausser le score.

Trois repères confirmés et uniques permettent d’estimer une translation médiane.
Les pistes restent associées une à une. Chaque vote valide pèse son score YOLO.
Un changement de classe exige le quorum et un poids supérieur de 15 % à celui
du meilleur concurrent. Un désaccord suspend la main courante. Une longue période
sans vote valide efface les preuves antérieures. En vidéo, si deux coins du recadrage
confirment le coin inférieur de la carte isolée, cette classe peut remplacer celle du
coin supérieur. La décision `confirm_bottom` conserve les prédictions sources dans le JSON.

`--trace` seul écrit les données, sans images. **`--events` active aussi la sauvegarde
locale d’images** pour les changements de classe, pertes, récupérations, doublons,
changements possibles d’identité et flou. Chaque dossier `events/<id>/` contient
`event.json`, `frames.jsonl` et les JPEG (grand côté au plus 960 pixels, coordonnées JSON
dans le repère original). Les incidents sont des indices à vérifier, statut `unverified`.
Le journal décrit le flux traité, même lorsque la présentation est verrouillée.

- Par défaut, trois images avant et trois après, dans la limite des images disponibles.
  Le tampon conserve au plus 7 éléments de 1 Mio chacun, rayon maximal 12.
- Au plus 12 dossiers par session et 2 secondes entre déclenchements. Les événements
  rapprochés restent dans la trace. La limite de 64 Mio couvre les données écrites par
  la trace et les clips de cette session, hors captures manuelles et `--save-every`.
  Les sessions antérieures sont conservées.

#### Essai de stabilité sur une vidéo de développement

Vidéo MJPEG de 120 images à 20 Hz, construite avec les photos 03 et 05, caméra simulée,
CUDA 0, taille 640, seuil 0,4. Les sorties YOLO brutes sont identiques entre les essais.
Le comptage LIVE exclut les résultats historiques. Un changement de classe est un changement
de prédiction sur le même identifiant entre deux images consécutives. On suit aussi les
changements d’identifiant pour une classe unique dans chacune de ces images.

| Configuration | LIVE | Changements de classe | Changements ID | Images/s hors ligne |
|---|---:|---:|---:|---:|
| Avant | 85/120 | 5 | 4 | 29,21 |
| Après | 87/120 | 1 | 0 | 28,10 |
| Après avec clips (intervalle 0,4 s) | 87/120 | 1 | 0 | 27,08 |

La seule transition restante correspond au remplacement de la scène à l’image 91.
Les deux versions retrouvent la main dès la première image nette après une brève
occultation et à la troisième après une longue absence ou un remplacement.
Des doublons persistent aux images 14 et 20. Sur une photo séparée de la séquence,
une traînée horizontale de 9 pixels ou une réduction à 65 % dans un canevas identique
a suffi à supprimer toutes les détections. Ces constats dépendent de la scène.
Les 52 classes ont été exercées par des votes synthétiques, sans mesure de précision
par classe sur caméra réelle. Les rapports locaux figurent sous
`results/stability/20261229_223545_52fsu73l/` (comparaison CSV et JSON, vidéo et incidents).

## 7. Résultats finaux et évaluation

Le modèle YOLO11n de la session `cards_30epochs` a été évalué au seuil de confiance 0,40.
Chaque photo contient cinq cartes. Une main est correcte si sa catégorie de poker est correcte.
La correspondance exacte exige les cinq cartes attendues sans doublon ni carte supplémentaire.

| Série du 30 décembre 2026 | Ensemble exact | Main correcte | Étiquettes manquantes / en trop |
|---|---:|---:|---:|
| Régression de développement (`data/final_test_20261230`) | 6/6 | 6/6 | 0 / 0 |
| Test indépendant (`data/holdout_20261230`) | **4/6 (66,7 %)** | **4/6 (66,7 %)** | 3 / 3 |

Les six premières photos ont servi à corriger le regroupement des coins sur des cartes
juxtaposées ou tournées. Leur score mesure la régression sur des exemples connus.
Les six autres photos proviennent d’une séance distincte, sans ajustement sur leurs réponses.
Ce petit échantillon limite la portée du résultat. Les rapports locaux correspondants sont
`results/production/20261230_213808_mv3cinhx` et `results/production/20261230_221233_18phqnef`.

### Trois erreurs de classification sur le test indépendant

| Photo | Carte réelle → prédiction | Conséquence |
|---|---|---|
| holdout_01 | Q♦ → 9♦ (QD → 9D) | Deux 9♦ prédits, main indisponible |
| holdout_04 | J♣ → J♠ (JC → JS) | Confusion de couleur |
| holdout_04 | Q♠ → 9♠ (QS → 9S) | Une paire annoncée au lieu de deux |

Les trois substitutions sont visibles dans les sorties YOLO avant regroupement.
Au seuil retenu, aucune des trois classes attendues ne figurait parmi les prédictions de la photo concernée.
Le post-traitement a réduit les étiquettes en trop de 33 à 3. Ces décomptes comparent
les listes de cartes, sans mesurer la localisation des boîtes.

### Débit de la webcam

L’essai final avec affichage et trace a traité 150 images en 8,31 s, soit **18,04 FPS**
(caméra 0, CUDA 0, taille 640, traitement moyen 33,03 ms hors acquisition et affichage).
Aucune main stable n’a été affichée pendant cet essai sans vérité terrain.
Le débit renseigne sur le fonctionnement de la boucle. L’exactitude en vidéo reste à mesurer.

### Reproduire les évaluations sous PowerShell

Les photos privées et les poids restent locaux. Avec les fichiers du groupe, exécuter
depuis la racine du dépôt les commandes suivantes, d’abord pour la régression puis pour le test indépendant.

```powershell
$model = "runs/detect/runs/cards_30epochs/weights/best.pt"
.\.venv\Scripts\python.exe -m src.evaluate --model $model --images data/final_test_20261230/images --csv data/final_test_20261230/ground_truth.csv --conf 0.4
.\.venv\Scripts\python.exe -m src.evaluate --model $model --images data/holdout_20261230/images --csv data/holdout_20261230/ground_truth.csv --conf 0.4
```

Chaque exécution crée un répertoire distinct sous `results/production/`. Consulter
`metrics.json`, `summary.csv`, `raw_summary.csv`, `errors.csv` et `predictions/`.
Pour une nouvelle séance sans prédictions visibles, lancer
`.\.venv\Scripts\python.exe -m src.capture_holdout --camera 0` (S pour enregistrer, Q pour quitter).
Compléter manuellement `ground_truth.csv` dans le dossier créé sous `data/holdout/` avant toute
inférence. Le format est illustré dans `data/production/ground_truth.example.csv`.
Garder ces séances séparées de l’entraînement et du réglage des paramètres.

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

**54 tests unitaires réussis** lors de la vérification finale. Exécution sans caméra ni poids :

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Les tests couvrent les mains, les annotations, les doublons, les votes, les changements de carte, les sauvegardes et la libération de la caméra simulée.

## 11. Historique du développement

### Résultats de développement du 29 décembre 2026

Six photos annotées du groupe dans `data/production/images/`, dont cinq mains de cinq cartes.
Ces images ont servi au développement. Réserver une nouvelle séance indépendante à la validation finale.
Pour les essais répétés, placer les images dans `data/public/images/` et utiliser `--split public`.
Le CSV voisin `ground_truth.csv` contient `filename,cards` avec les cartes séparées par des espaces.
La colonne facultative `complete` permet d’exclure les annotations partielles avec la valeur `false`.

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --model runs/detect/runs/cards_30epochs/weights/best.pt --conf 0.4
```

| Configuration | Ensemble exact | Main correcte | Étiquettes manquantes / en trop |
|---|---:|---:|---:|
| 30 époques, sorties brutes | 1/6 | 0/5 | 2 / 12 |
| 30 époques, contours et réexamen local | 2/6 | 1/5 | 2 / 7 |
| 30 époques, avec comparaison des coins opposés | 3/6 | 2/5 | 2 / 5 |
| Ancien modèle, même traitement final | 3/6 | 2/5 | 4 / 2 |

Le gain sur le nouveau modèle vient de `test_05.jpg`. Les images 01, 04 et 06 restent incorrectes.
Ces nombres mesurent les étiquettes par photo, sans suivi temporel ni mesure de localisation.
Rapports locaux dans `results/production/` pour les essais `20261229_213310_e0uiy4sc`,
`20261229_213422_ek4dymbr` et `20261229_214043_q93vn0f9`. Comparer `raw_summary.csv`,
`summary.csv`, `errors.csv` et `metrics.json`.

Avec le modèle 30 époques, CUDA 0, seuil 0,4 et taille 640, la caméra 0 avec affichage
a fourni 90 images en 3,82 s (23,57 images/s, traitement moyen 13,95 ms). Aucune main
validée durant cet essai technique. Une vidéo MJPEG 800 × 600 à 15 images/s a été synthétisée
à partir des six photos (10 vues légèrement décalées puis 5 images noires par photo).
Lecture sans fenêtre ni sauvegarde à 51,47 images/s, avec une main affichée sur 13 des 90 images.
Ce débit hors ligne dépend du contenu et du matériel. La fréquence d’affichage d’une main
ne mesure pas son exactitude. Les deux essais incluent la première inférence et excluent le chargement du modèle.

## 12. Présentation finale

Module : **MSMIN5IN58 — Vision par Ordinateur**

Date : **5 janvier 2027**

Format : **10 minutes de présentation + 5 minutes de questions**.

Livrables : code Python et présentation.

Le projet devra présenter la problématique, les données, la méthodologie, les résultats obtenus sur des données indépendantes et une analyse critique des limites du modèle.
