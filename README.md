# DLA_Lightweight_model_polyphonic_transcription

GitHub pour le projet de deep learning avancé du M2 S1 de Sorbonne Université.
Membres du groupe : Amaury Jacob, Florian Tholin et Sharaine Malarvijy.

## Enviroment virtuel

```bash
python3.9 -m venv .venv
source .venv/bin/activate
```

## Installation de guitarset

Après avoir lancer l'enviroment virtuel
```bash 
python -m basic_pitch.data.download guitarset \
    --source ./data_raw/guitarset \
    --destination ./data/guitarset \
    --runner DirectRunner \
    --split-seed 42
```