import jax
import numpy as np
import pytest

from mgc_jax import stratified_folds
from mgc_jax.cnn import N_CLASSES, N_MELS, forward, init_cnn, train_cnn, window_proba
from mgc_jax.windows import (WIN_FRAMES, aggregate_track_proba, band_stats,
                             standardize_windows, track_split_windows, windows_from_logmel)


def test_windows_shape_and_content():
    S = np.arange(N_MELS * 1292, dtype=np.float32).reshape(N_MELS, 1292)
    W = windows_from_logmel(S)
    assert W.shape == (10, WIN_FRAMES, N_MELS)  # 1292 // 129 = 10, Rest 2 Frames entfällt
    np.testing.assert_array_equal(W[0], S[:, :WIN_FRAMES].T)
    np.testing.assert_array_equal(W[1], S[:, WIN_FRAMES:2 * WIN_FRAMES].T)  # nicht überlappend


def test_forward_shape():
    params = init_cnn(jax.random.PRNGKey(0))
    out = forward(params, np.zeros((4, WIN_FRAMES, N_MELS), dtype=np.float32))
    assert out.shape == (4, N_CLASSES)


def test_track_split_never_leaks_windows():
    rng = np.random.default_rng(0)
    n_tracks, per_track = 60, 10
    y_track = np.repeat(rng.integers(0, N_CLASSES, n_tracks), 1)
    track_of_window = np.repeat(np.arange(n_tracks), per_track)
    for tr, te in stratified_folds(y_track, 10, seed=1000):
        w_tr, w_te = track_split_windows(track_of_window, tr, te)
        assert set(track_of_window[w_tr]).isdisjoint(set(track_of_window[w_te]))
        assert len(w_te) == len(te) * per_track


def test_track_split_rejects_overlap():
    track_of_window = np.repeat(np.arange(3), 4)
    with pytest.raises(ValueError):
        track_split_windows(track_of_window, np.array([0, 1]), np.array([1, 2]))


def test_standardization_uses_train_stats_only():
    rng = np.random.default_rng(0)
    W_train = rng.normal(0.0, 1.0, (200, WIN_FRAMES, N_MELS)).astype(np.float32)
    W_test = (rng.normal(0.0, 1.0, (50, WIN_FRAMES, N_MELS)) + 5.0).astype(np.float32)
    mean, std = band_stats(W_train)
    z_train = standardize_windows(W_train, mean, std)
    z_test = standardize_windows(W_test, mean, std)  # Statistik kommt nur aus Train
    assert abs(float(z_train.mean())) < 0.01
    assert abs(float(z_test.mean()) - 5.0) < 0.05  # Test bleibt verschoben, wird nicht mitgemittelt


def test_aggregate_is_mean_per_track_then_argmax():
    P = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.7, 0.3]])
    track_of_window = np.array([0, 0, 1, 1])
    agg = aggregate_track_proba(P, track_of_window, n_tracks=2)
    np.testing.assert_allclose(agg, [[0.55, 0.45], [0.65, 0.35]])
    assert agg.argmax(axis=1).tolist() == [0, 0]


def test_training_learns_separable_windows():
    rng = np.random.default_rng(0)
    n, y = 240, rng.integers(0, 2, 240)
    X = rng.normal(0, 1, (n, WIN_FRAMES, N_MELS)).astype(np.float32)
    X[y == 1, :, :8] += 2.0  # Klasse 1 hat erhöhte Energie in den ersten 8 Bändern
    params = train_cnn(X, y, steps=150, lr=3e-3, seed=0)
    pred = window_proba(params, X).argmax(axis=1)
    assert np.mean(pred == y) > 0.9
