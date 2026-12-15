# DLA_Lightweight_model_polyphonic_transcription

GitHub pour le projet de deep learning avancé du M2 S1 de Sorbonne Université.

Membres du groupe : Amaury Jacob, Florian Tholin et Sharaine Malarvijy.

## 1. Installation

### Prérequis

Python 3.11 et SoX.

Sur macOS :

```bash
brew install sox
```

Sur Fedora :

```bash
sudo dnf install sox
```

Sur Debian/Ubuntu :

```bash
sudo apt install sox
```

### Environnement Python

Depuis la racine du projet :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Installation des datasets et dépôts de référence

### Dépôt Spotify

Notre implémentation reprend les conventions de Basic Pitch. Le paquet officiel `basic-pitch==0.4.0` sert aux comparaisons et à l’évaluation.

Le clone sert uniquement à consulter le code source et fournit le WAV de démonstration utilisé par les notebooks CNN et de test d’inférence.

Rq: On peut juste copier le .wav et supprimer le repo ? Le code est déjà dans l'environnement virtuel.

```bash
git clone https://github.com/spotify/basic-pitch.git basic-pitch-spotify
git -C basic-pitch-spotify checkout --detach v0.4.0
```

Le WAV de démonstration est dans `basic-pitch-spotify/tests/resources/vocadito_14.wav`, chemin utilisé par le notebook d’inférence. Si le notebook CNN indique encore `basic-pitch/tests/resources/vocadito_14.wav`, faire pointer sa variable `audio_path` vers le WAV du clone.

### Installation de GuitarSet

Après avoir activé l’environnement virtuel :

1. **Télécharger l'index et les fichiers bruts nécessaires dans `./data_raw/guitarset` :**

    ```bash
    python -c "import mirdata; mirdata.initialize('guitarset', data_home='./data_raw/guitarset').download(partial_download=['index', 'annotations', 'audio_mic', 'audio_mix'])"
    ```

**Téléchargement partiel : environ 4 Go.**

2. **(Facultatif, pour les comparaisons avec le code officiel) Lancer le prétraitement de `basic-pitch` vers `./data_basic_pitch/guitarset` :**

    2.1. Appliquer les patchs au paquet PyPI depuis l’environnement virtuel. Ils sélectionnent `LOOPBACK` pour Beam et limitent les téléchargements aux fichiers GuitarSet nécessaires.

    ```bash
    python - <<'PY'
    from pathlib import Path
    from basic_pitch.data.datasets import guitarset
    path = Path(guitarset.__file__)
    code = path.read_text()
    code = code.replace('"DOCKER"', '"LOOPBACK"').replace("'DOCKER'", "'LOOPBACK'")
    if '"environment_type": "LOOPBACK"' not in code and "'environment_type': 'LOOPBACK'" not in code:
        anchor = '"environment_config": known_args.sdk_container_image,'
        assert anchor in code, "Bloc Beam introuvable dans le paquet installé"
        code = code.replace(anchor, '"environment_type": "LOOPBACK",\n        ' + anchor, 1)
    code = code.replace(
        'self.guitarset_remote.download()',
        "self.guitarset_remote.download(partial_download=['index', 'annotations', 'audio_mic', 'audio_mix'])",
    )
    path.write_text(code)
    print(f"Patch appliqué à {path}")
    PY
    ```

    2.2. Lancer le traitement (`direct_num_workers=4` limite le parallélisme)

    ```bash
    python -m basic_pitch.data.download guitarset \\
        --source ./data_raw/guitarset \\
        --destination ./data_basic_pitch/guitarset \\
        --runner DirectRunner \\
        --split-seed 42 \\
        --direct_num_workers=4
    ```

Les trois dossiers ont des rôles distincts :

| Dossier | Contenu |
|---|---|
| `data_raw/guitarset/` | WAV et annotations JAMS d'origine |
| `data_basic_pitch/guitarset/` | Dataset de référence généré par Spotify |
| `data/guitarset/` | Dataset généré par notre implémentation |

## 3. Génération de notre dataset

```bash
python -m modules_pretraitement.datasets.guitarset \\
    --source ./data_raw/guitarset \\
    --destination ./data/guitarset \\
    --split-seed 42
```

On rééchantillonne les prises à 22 050 Hz, construit les cibles `note`, `onset` et `contour`, puis enregistre les prises complètes au format TFRecord de Spotify.

| Partition | Proportion par défaut | Prises |
|---|---:|---:|
| Train | 80 % | 288 |
| Validation | 10 % | 36 |
| Test | 10 % | 36 |

Comme chez Spotify, chaque partition contient un `index.csv` (la liste des identifiants `track_id` des prises appartenant à une partition) et des fichiers TFRecord (5 prises par fichier par défaut).

### Paramètres

| Option | Rôle | Défaut |
|---|---|---|
| `--source` | Données brutes | `./data_raw/guitarset` |
| `--destination` | Dataset généré | `./data/guitarset` |
| `--split-seed` | Graine du partitionnement | Aléatoire si absente ou nulle |
| `--train-percent` | Proportion train | `0.80` |
| `--validation-percent` | Proportion validation | `0.10` |
| `--batch-size` | Prises par TFRecord | `5` |

Le test correspond au reste. Les proportions train et validation sont positives ou nulles et leur somme doit être strictement inférieure à 1.

Pour modifier les partitions, relancer la commande avec les paramètres souhaités, par exemple `--split-seed 24 --train-percent 0.70 --validation-percent 0.15`. Le dataset est entièrement reconstruit à partir des données brutes et remplacé après génération réussie.

Alternative en Python :

```python
from modules_pretraitement.datasets.guitarset import generate_dataset
generate_dataset("./data_raw/guitarset", "./data/guitarset", split_seed=42)
```

## 4. Intégration dans le CNN

Voir [INTEGRATION_CNN.md](INTEGRATION_CNN.md) pour utiliser le DataLoader custom, configurer les augmentations et intégrer la CQT et le Harmonic Stacking dans `cnn.ipynb`.
