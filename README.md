# Poker YOLO — Reconnaissance de cartes et de mains de poker

Projet de vision par ordinateur (EPF) : reconnaissance des cartes (52 classes), interprétation des mains de cinq cartes et évaluation sur des photos indépendantes. **Code de démarrage : aucun résultat d'entraînement n'est revendiqué.**

## Données

Dataset candidat : [Playing Cards — Augmented Startups (Roboflow Universe)](https://universe.roboflow.com/augmented-startups/playing-cards-ow27d/dataset/4), licence affichée *Public Domain* (vérifier les conditions au téléchargement). Exportez en **YOLOv8 / Ultralytics** et décompressez sous `data/training/` avec `data.yaml`, `train/`, `valid/` (ou `val/`) et éventuellement `test/`. Vérifiez les chemins absolus/fictifs éventuellement inscrits dans `data.yaml` : `path` doit pointer sur le dossier local du dataset et `train`/`val` vers les répertoires d'images existants. Ne commitez pas les images.

Le **jeu de production** doit être indépendant : photos prises séparément, sans mélanger les images de la même séance entre entraînement et production. Complétez `data/production/ground_truth.csv` sur le modèle `ground_truth.example.csv` et stockez les photos correspondantes dans `data/production/images/`. **Ne pas utiliser les photos de production pour entraîner ou régler les hyperparamètres.** Vérifiez les licences et droits à l'image.

## Environnement Windows — Python 3.14 / RTX 4060

Dans `E:\poker-yolo`, l'environnement `.venv` est déjà créé. À partir du terminal VS Code :

```powershell
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Pour PyTorch CUDA, utilisez la version CUDA PyTorch déjà installée et vérifiée (`torch.cuda.is_available()` est `True`).

## Commandes

```powershell
# Vérifier le format et les chemins du jeu de données
.\.venv\Scripts\python.exe -m src.check_dataset

# Entraîner sur GPU (les résultats vont dans runs/)
.\.venv\Scripts\python.exe -m src.train --epochs 50 --batch 8

# Détecter une image (remplacer le chemin des poids et de l'image)
.\.venv\Scripts\python.exe -m src.detect --model runs/cards/weights/best.pt --image data/production/images/photo001.jpg

# Évaluation transparente sur photos indépendantes
Copy-Item data/production/ground_truth.example.csv data/production/ground_truth.csv
# Éditer le CSV avec les vraies réponses puis :
.\.venv\Scripts\python.exe -m src.evaluate --model runs/cards/weights/best.pt
```

Attention : Ultralytics peut créer `runs/cards2/`, `runs/cards3/` ... au fil des entraînements ; adaptez le chemin de `best.pt`. Le script de détection ne peut analyser une main que s'il détecte **exactement cinq cartes distinctes** et reconnaît des étiquettes comme `AS`, `10D`, `KH`. Contrôlez les noms réels des 52 classes dans `data.yaml`.

## Métriques et limites

- Métriques d'entraînement/validation : mAP50, precision, recall produits par Ultralytics (sur le dataset public).
- Métriques indépendantes : **exact card-set accuracy** et **five-card hand accuracy** sur le CSV de photos de production, plus les erreurs individuelles.
- Ces métriques sont par image ; elles ne sont **pas** des métriques de localisation (IoU/mAP de production). Une évaluation d'objets complète nécessitera des annotations `bbox` manuelles indépendantes pour calculer précision, rappel et mAP sur la production.
- Analyser éclairage, occlusion, reflets, orientation et distribution des prises de vue.

## GitHub

Le fichier `.gitignore` exclut les modèles, photos, exports, résultats et environnements. Vérifiez `git status` avant tout `git push`. Pour partager un modèle, utilisez un lien de stockage autorisé ou une release, sans publier de photos personnelles.
