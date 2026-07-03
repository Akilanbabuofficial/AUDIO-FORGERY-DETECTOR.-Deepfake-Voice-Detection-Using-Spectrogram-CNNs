"""
Audio Data Generator
Loads audio files in batches to avoid RAM overflow.
"""

import os
import numpy as np
import random
import keras
from src.preprocess import preprocess_audio
from src.features import extract_mel_spectrogram, prepare_cnn_input, pad_features, normalize_features


class AudioDataGenerator(keras.utils.Sequence):
    """
    Keras-compatible generator that loads audio files batch by batch.
    Prevents RAM overflow when dealing with large datasets (60k+ files).
    """

    def __init__(self, file_paths: list, labels: list,
                 sr: int = 16000, duration: float = 3.0,
                 batch_size: int = 16, target_width: int = None,
                 shuffle: bool = True):
        """
        Args:
            file_paths  : List of absolute paths to audio files
            labels      : Corresponding labels (0=real, 1=fake)
            sr          : Sample rate
            duration    : Fixed clip duration in seconds
            batch_size  : Number of files per batch
            target_width: Pad/truncate spectrogram to this width
            shuffle     : Shuffle after every epoch
        """
        self.file_paths   = file_paths
        self.labels       = np.array(labels)
        self.sr           = sr
        self.duration     = duration
        self.batch_size   = batch_size
        self.target_width = target_width
        self.shuffle      = shuffle
        self.indices      = np.arange(len(self.file_paths))

        # Compute target_width from one sample if not given
        if self.target_width is None:
            self.target_width = self._compute_target_width()

        self.on_epoch_end()

    def _compute_target_width(self) -> int:
        """Load one file to figure out the spectrogram width."""
        audio = preprocess_audio(self.file_paths[0],
                                 sr=self.sr,
                                 duration=self.duration)
        spec  = extract_mel_spectrogram(audio, sr=self.sr)
        feat  = prepare_cnn_input(spec)
        return feat.shape[1]   # width dimension

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return int(np.floor(len(self.file_paths) / self.batch_size))

    def __getitem__(self, index: int):
        """Load and return one batch."""
        batch_indices = self.indices[
            index * self.batch_size:(index + 1) * self.batch_size
        ]

        batch_X = []
        batch_y = []

        for i in batch_indices:
            try:
                audio = preprocess_audio(
                    self.file_paths[i],
                    sr=self.sr,
                    duration=self.duration
                )
                spec  = extract_mel_spectrogram(audio, sr=self.sr)
                feat  = prepare_cnn_input(spec)              # (H, W, 1)
                feat  = np.expand_dims(feat, axis=0)         # (1, H, W, 1)
                feat  = pad_features(feat, self.target_width)
                feat  = normalize_features(feat)
                batch_X.append(feat[0])
                batch_y.append(self.labels[i])
            except Exception as e:
                # Skip broken files — replace with zeros so batch size stays stable
                print(f"  Skipped {self.file_paths[i]}: {e}")
                continue

        if len(batch_X) == 0:
            # Fallback: return empty arrays (shouldn't happen normally)
            dummy_shape = (64, self.target_width, 1)
            return np.zeros((1, *dummy_shape)), np.zeros((1,))

        return np.array(batch_X), np.array(batch_y)

    def on_epoch_end(self):
        """Shuffle indices after every epoch."""
        if self.shuffle:
            np.random.shuffle(self.indices)


def build_file_lists(data_dir: str,
                     max_per_class: int = None,
                     random_state: int = 42):
    """
    Scan data/real/ and data/fake/ and return file path + label lists.

    Args:
        data_dir       : Base data directory
        max_per_class  : Cap files per class (None = use all)
        random_state   : Seed for reproducible shuffling

    Returns:
        Tuple[list, list]: (file_paths, labels)
    """
    random.seed(random_state)

    all_paths  = []
    all_labels = []

    classes = {'real': 0, 'fake': 1}

    for class_name, label in classes.items():
        class_dir = os.path.join(data_dir, class_name)

        if not os.path.exists(class_dir):
            print(f"Warning: {class_dir} not found — skipping.")
            continue

        files = [
            os.path.join(class_dir, f)
            for f in os.listdir(class_dir)
            if f.endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))
        ]

        random.shuffle(files)

        if max_per_class:
            files = files[:max_per_class]

        all_paths.extend(files)
        all_labels.extend([label] * len(files))

        print(f"  [{class_name}] {len(files):,} files registered")

    return all_paths, all_labels