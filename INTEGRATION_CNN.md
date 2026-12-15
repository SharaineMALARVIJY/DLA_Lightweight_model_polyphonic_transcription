# Intégration du prétraitement dans le CNN

Après avoir généré le dataset (voir [README.md](README.md)), utiliser les modules suivants dans `cnn.ipynb`.

## 1. DataLoader

Le Data Loader lit les TFRecords, extrait les fenêtres audio et leurs cibles, puis forme les batchs. Il ne modifie pas les partitions.

### Entraînement et validation

```python
from modules_pretraitement.data_loader import prepare_datasets
train_raw, val_raw = prepare_datasets(
    datasets_base_path="./data",
    datasets_to_use=["guitarset"],
    dataset_sampling_frequency=[1.0],
    duration=2,
    batch_size=2,
    training_shuffle_buffer_size=100,
    validation_steps=20,
    seed=42,
)
```

Dans `cnn.ipynb`, il faut remplacer l'import du DataLoader Spotify :

```python
from modules_pretraitement import data_loader as tf_example_deserialization
```

Notre DataLoader renvoie les mêmes dimensions que celui de Spotify.  

La fonction `prepare_batch` définie dans `cnn.ipynb` reste donc utilisable sans modification.

### Paramètres

| Paramètre | Rôle |
|---|---|
| `datasets_base_path` | `./data` ou `./data_basic_pitch` |
| `datasets_to_use` | Corpus à charger |
| `dataset_sampling_frequency` | Poids de sélection des corpus par TFRecord (`[1.0]` pour GuitarSet seul) |
| `duration` | Durée nominale des fenêtres (2 s par défaut) |
| `batch_size` | Fenêtres par lot |
| `train_windows_per_track` | Fenêtres par prise en train (20) |
| `validation_windows_per_track` | Fenêtres par prise en validation (5) |
| `training_shuffle_buffer_size` | Taille du buffer de mélange (0 pour désactiver) |
| `validation_steps` | Nombre de lots retenus pour la validation |
| `filter_silent` | Exclure les fenêtres sans note ni contour actif |
| `seed` | Graine des tirages de fenêtres |
| `augmentation_effects` | Effets audio (aucun par défaut) |
| `num_parallel_reads` | Parallélisme de lecture (1) |
| `num_parallel_calls` | Parallélisme de traitement (1) |
| `prefetch` | Lots préparés à l'avance (1) |

Comme chez Spotify, le train et la validation sont parcourus en boucle. Avec `validation_steps=20`, on retient 20 lots de validation, sans augmentation. On indique également `validation_steps=20` dans `model.fit()` pour les parcourir une fois par époque. Notre lecteur ne nécessite pas de cache de validation sur disque.

### Test

```python
from modules_pretraitement.data_loader import prepare_test_dataset
test_ds = prepare_test_dataset(
    "./data", datasets_to_use=["guitarset"],
    batch_size=2, windows_per_track=5,
)
```

Le test fournit un ensemble fini de fenêtres, sans augmentation ni répétition. Pour Keras, utiliser `test_ds.map(prepare_batch)`. Il ne s'agit pas d'une évaluation sur des morceaux complets.

### Format des lots

```python
audio, targets, weights = next(iter(train_raw))
```

Pour des fenêtres de 2 s et un lot de taille `B` :

| Tenseur | Forme |
|---|---|
| `audio` | `(B, 43844, 1)` |
| `targets["note"]` | `(B, 172, 88)` |
| `targets["onset"]` | `(B, 172, 88)` |
| `targets["contour"]` | `(B, 172, 264)` |
| `weights` | `(B,)` par cible |

## 2. Augmentations audio

Désactivées par défaut, elles s'appliquent uniquement aux fenêtres d'entraînement, sans modifier les cibles ni les poids.

```python
from modules_pretraitement.augmentation import add_noise, equalize, reverberate
effects = (
    (0.50, lambda audio, seed: add_noise(audio, snr_db=30, seed=seed)),
    (0.50, lambda audio, seed: equalize(audio, gain_db=3)),
    (0.25, lambda audio, seed: reverberate(audio, decay_seconds=0.35, seed=seed)),
)
```

Ajouter `augmentation_effects=effects` à l'appel de `prepare_datasets()` (section 1). Chaque couple contient la probabilité d'application et la fonction de transformation. Les effets sont tirés à nouveau au fil de l'entraînement.

L'article décrit ces trois effets sans préciser leurs réglages ni leurs probabilités : les valeurs ci-dessus sont des exemples.

## 3. Entrée spectrale du CNN

Comme chez Spotify, le modèle reçoit directement les fenêtres audio. La fonction `spectral_features()` réalise la CQT et le Harmonic Stacking avant les couches convolutionnelles du CNN.

```python
import tensorflow as tf
from modules_pretraitement.constants import window_dimensions
from modules_pretraitement.spectral import spectral_features
duration = 2
samples, frames = window_dimensions(duration)
inputs_audio = tf.keras.Input(shape=(samples, 1))
x = spectral_features(inputs_audio)
# Raccorder x aux convolutions du CNN.
```

On peut modifier la durée des fenêtres :

| Durée nominale de la fenêtre | Nombre d’échantillons audio | Sortie après CQT+Stack (Batch size, trames temporelles, bandes fréquentielles, canaux harmoniques) |
|---|---:|---|
| 1 s | 21 794 | `(B, 86, 264, 8)` |
| 2 s | 43 844 | `(B, 172, 264, 8)` |
| 4 s | 87 944 | `(B, 344, 264, 8)` |

Si la durée des fenêtres est modifiée, utiliser la même valeur de

`duration` dans `prepare_datasets()` et `window_dimensions()`.

## 4. Prétraitement en inférence (facultatif : spotify utilise Librosa)

Le rééchantillonnage SoX, le découpage audio et la représentation spectrale sont communs à l’entraînement et à l’inférence. Pour l'inférence, on peut donc charger et découper l’audio avec les mêmes fonctions qu'à l'entraînement (nécessite SoX installé sur la machine faisant l'inférence). Note : le code spotify utilise Librosa (pas d'installation nécessaire, mais fonction différente de l'entraînement).

```python
from pathlib import Path

from modules_pretraitement.audio import load_audio
from modules_pretraitement.windowing import extract_audio_window

# audio_path désigne le fichier à transcrire et model le modèle déjà chargé.
audio = load_audio(Path(audio_path))
window = extract_audio_window(audio, start=0, duration=2)
predictions = model(window[None, ...], training=False)
```

`load_audio` renvoie un tableau mono `float32` à 22 050 Hz. `window[None, ...]` ajoute l’axe de lot. Utiliser une durée compatible avec l’entrée du modèle, qui calcule déjà la CQT et l’empilement harmonique. Cet exemple traite une seule fenêtre. Pour transcrire une prise complète, il faut parcourir le signal et assembler les prédictions des fenêtres.
