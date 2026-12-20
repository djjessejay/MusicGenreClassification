"""Fensterung und Track-Gruppierung für das CNN (H4).

Regeln aus hypotheses/H4_cnn_on_mel_frames.md: 22050 Hz, n_fft 2048, hop 512, 128 Mel-Bänder,
dB mit ref=np.max je Track, nicht überlappende Fenster zu 129 Frames (rund 3 s).
Alle Fenster eines Tracks liegen in derselben Fold-Seite (siehe track_split_windows).
"""
from __future__ import annotations

import numpy as np

SR = 22050
N_FFT = 2048
HOP = 512
N_MELS = 128
WIN_FRAMES = 129


def logmel_from_file(path: str) -> np.ndarray:
    """Log-Mel-Spektrogramm (128, T) in dB. librosa-Standard top_db=80 bleibt aktiv (in der Spezifikation nicht genannt)."""
    import librosa

    y, sr = librosa.load(path, sr=SR, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(S, ref=np.max)


def windows_from_logmel(S: np.ndarray) -> np.ndarray:
    """(128, T) -> (n_win, 129, 128), nicht überlappend. Der Rest unter 129 Frames entfällt."""
    n = S.shape[1] // WIN_FRAMES
    if n == 0:
        return np.empty((0, WIN_FRAMES, S.shape[0]), dtype=np.float32)
    W = S[:, : n * WIN_FRAMES].T.reshape(n, WIN_FRAMES, S.shape[0])
    return W.astype(np.float32)


def band_stats(W_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mittel und Standardabweichung je Mel-Band, nur aus Trainingsfenstern (N, T, 128)."""
    flat = W_train.reshape(-1, W_train.shape[-1])
    mean = flat.mean(axis=0, dtype=np.float64)
    std = flat.std(axis=0, dtype=np.float64)
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def standardize_windows(W: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((W - mean) / std).astype(np.float32)


def track_split_windows(track_of_window: np.ndarray, train_tracks: np.ndarray,
                        test_tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fensterindizes für Train- und Test-Tracks. Ein Track landet nie auf beiden Seiten."""
    if np.intersect1d(train_tracks, test_tracks).size:
        raise ValueError("Track in Train und Test (Leakage)")
    in_train = np.isin(track_of_window, train_tracks)
    in_test = np.isin(track_of_window, test_tracks)
    return np.flatnonzero(in_train), np.flatnonzero(in_test)


def aggregate_track_proba(P: np.ndarray, track_of_window: np.ndarray, n_tracks: int) -> np.ndarray:
    """Mittel der Fenster-Wahrscheinlichkeiten je Track (H4-Regel vor dem Argmax)."""
    sums = np.zeros((n_tracks, P.shape[1]), dtype=np.float64)
    counts = np.zeros(n_tracks, dtype=np.float64)
    np.add.at(sums, track_of_window, P)
    np.add.at(counts, track_of_window, 1.0)
    return sums / np.maximum(counts, 1.0)[:, None]
