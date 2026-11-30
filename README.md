# Enveda CASMI 2026

Projet de modélisation pour le concours Kaggle **Enveda CASMI 2026 – Molecule ID From Mass Spectra**.

Objectif : pour chaque molécule du jeu test, classer jusqu'à 25 structures candidates (SMILES) à partir de spectres MS/MS. Le score officiel est le MRR@25, calculé par molécule après canonicalisation tautomerique RDKit et comparaison de l'InChIKey14.

## État du projet

- Données de test et `sample_submission.csv` inspectés localement.
- Le jeu test contient 1 213 spectres et 400 molécules.
- Le jeu train est volumineux (environ 3 Go) et n'est pas versionné dans Git.
- Première étape : inspection en flux du Parquet, sans charger toutes les colonnes en mémoire.

## Installation

Python 3.11 ou plus récent recommandé.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Récupérer les données

Accepter les règles du concours sur Kaggle, puis depuis la racine du dépôt :

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data\raw
Expand-Archive data\raw\enveda-CASMI26-molecule-id-mass-spectra.zip data\raw -Force
```

Les fichiers locaux sont ignorés par Git et ne seront pas envoyés au dépôt.

## Inspecter les fichiers

```powershell
python scripts\inspect_data.py data\raw\train.parquet
python scripts\inspect_data.py data\raw\test.parquet
```

Le script imprime le schéma et les métadonnées Parquet, puis compte les lignes et identifiants en parcourant le fichier par petits lots.

## Plan de travail

1. Vérifier les colonnes et unités du jeu d'entraînement.
2. Créer une validation locale séparée par molécule et calculer le MRR@25 officiel.
3. Établir une référence par recherche de spectres similaires, filtrage par masse précurseur et agrégation des spectres d'une même molécule.
4. Comparer cette référence aux représentations pré-entraînées (par ex. DreaMS ou CMSSP) si leur format et leur licence conviennent.
5. Préparer un notebook Kaggle hors ligne qui écrit `submission.csv` au format demandé.

## Liens

- [Concours Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- [MassSpecGym](https://github.com/pluskal-lab/MassSpecGym)
- [DreaMS](https://github.com/pluskal-lab/DreaMS)
- [CMSSP sur Hugging Face](https://huggingface.co/OliXio/CMSSP)
