import numpy as np
from adaptive_rag.thresholds import evaluate


def world(informative):
    rng = np.random.default_rng(0)
    n = 500
    easy = rng.integers(0, 2, n)
    Q = np.zeros((n, 4))
    Q[:, 0] = easy
    Q[:, 1:] = 1 - easy[:, None]
    C = np.tile([0.02, 0.2, 0.5, 1.0], (n, 1))
    s = (easy if informative else rng.integers(0, 2, n)) + rng.normal(0, 0.05, n)
    return {"draft": s, "basic": s, "gap": s}, Q, C, np.zeros(n)


def test_useful_signal_wins_and_noise_does_not():
    good = evaluate(*world(True), [0.5])["0.5"]["draft_conf"]
    assert good["global"]["significant_gain"] and good["dataset"]["significant_gain"]
    assert not evaluate(*world(False), [0.5])["0.5"]["draft_conf"]["global"]["significant_gain"]
