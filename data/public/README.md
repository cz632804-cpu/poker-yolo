# Évaluation publique et rapport final

Utiliser `data/public/images/` pour les essais répétés et `data/production/images/` pour
l’évaluation finale après avoir fixé le modèle et le seuil. Garder les séances de prise
de vue séparées. Aucun de ces dossiers ne sert à l’entraînement.

Depuis la racine du projet, dans PowerShell :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.evaluate --split public --conf 0.4
.\.venv\Scripts\python.exe -m src.evaluate --split production --conf 0.4
```

Placer un fichier facultatif `ground_truth.csv` à côté du dossier `images`.
Le format historique `filename,cards` suppose que chaque ligne énumère **toutes**
les cartes visibles, séparées par des espaces, sans doublon. Pour une annotation
partielle, ajouter une colonne `complete` et indiquer `false` (ou `true` pour une
ligne exhaustive). Omettre les images sans réponse. Une liste vide, une carte
inconnue ou un nom répété invalide l’annotation. Ne pas recopier les prédictions.

Chaque exécution crée `results/<split>/<identifiant>/`. Consulter `summary.csv`
pour toutes les images, `errors.csv` et `errors/` pour les cas à examiner, y compris
les alertes sans vérité terrain. Les images annotées et les prédictions originales
après le seuil YOLO sont dans `images/` et `predictions/`.

Dans `metrics.json`, seuls les résultats avec annotation complète valide et inférence
réussie entrent dans le taux de correspondance exacte. Le taux de réussite de la
main porte sur les références de cinq cartes, une main indisponible compte comme
un échec. Les écarts de listes comptent les occurrences manquantes et excédentaires.
Une substitution compte dans les deux sens. Aucun appariement spatial ni calcul
de mAP. Une mesure indisponible vaut `null`. Vérifier les statuts, les erreurs
d’inférence et les annotations inutilisées avant de publier les chiffres.
