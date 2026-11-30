# Enveda CASMI 2026 – DeepMind & MoMoA AI Fusion

Projet de modélisation pour le concours Kaggle **Enveda CASMI 2026 – Molecule ID From Mass Spectra**.

**Objectif** : pour chaque molécule du jeu test (400 molécules, 1 213 spectres MS/MS), classer jusqu'à 25 structures candidates (SMILES). Le score officiel est le **MRR@25**, calculé par molécule après canonicalisation tautomérique RDKit et comparaison de l'InChIKey14.

---

## Architecture de Fusion AI & DeepMind

Ce projet intègre les paradigmes des modèles de recherche de pointe et des architectures multi-agents :

1. **DeepMind Scientific Foundations** :
   - **AlphaFold & AlphaGenome** : Approche multi-échelles liant structure moléculaire, conformations et précurseurs métabolomiques.
   - **Gemma & Chemical Language Modeling** : Représentations vectorielles et raisonnement sur les chaînes SMILES.
   - **AlphaEvolve & Quantum AI** : Optimisation continue des métriques spectrales et pénalités de dérive massique (ppm).

2. **MoMoA (Mixture of Multi-Agents)** :
   - Intégré dans `agents/momoa` et `agents/momoa-researcher`.
   - Consensus multi-agents pour l'agrégation des spectres d'une même molécule mesurés à différentes énergies de collision (ex. 20 eV, 40 eV, 60 eV).

3. **Moteur d'indexation accéléré** :
   - Recherche binaire $O(\log N)$ via `np.searchsorted` sur la masse précurseur indexée.
   - Respect strict de l'intégrité des 400 `molecule_id` uniques sans doublon, ordonnés selon `sample_submission.csv`.

---

## État du projet & Soumissions Kaggle

- **Jeu test** : 1 213 spectres regroupés en 400 molécules cibles.
- **Notebook de soumission** : `kaggle/casmi-submit/casmi_submit.ipynb`.
- **Kernel Kaggle officiel** : `redaelkrouchni2/casmi-2026-deepmind-momoa-fusion-submit`.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Téléchargement des données Kaggle

```bash
mkdir -p data/raw
export KAGGLE_API_TOKEN=<votre_token>
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
unzip data/raw/enveda-CASMI26-molecule-id-mass-spectra.zip -d data/raw
```

### Déploiement du Notebook sur Kaggle

```bash
kaggle kernels push -p kaggle/casmi-submit
kaggle kernels status redaelkrouchni2/casmi-2026-deepmind-momoa-fusion-submit
```

---

## Liens Utiles

- [Concours Kaggle Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- [DeepMind AlphaFold](https://deepmind.google/science/alphafold/)
- [DeepMind AlphaGenome](https://deepmind.google/science/alphagenome/)
- [DeepMind AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)
- [Google Gemma](https://deepmind.google/models/gemma/)
- [Google Quantum AI](https://quantumai.google/)
