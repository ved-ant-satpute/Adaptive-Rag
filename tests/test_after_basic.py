import numpy as np
from adaptive_rag.after_basic import evaluate


def world(n=400):
    rng = np.random.default_rng(0)
    hard = rng.integers(0, 2, n)
    Q = np.zeros((n, 4))
    Q[:, 1] = 1 - hard          # Basic solves the easy ones
    Q[:, 3] = hard              # Multi solves the hard ones
    C = np.tile([0.0, 0.2, 0.5, 1.0], (n, 1))
    return hard[:, None] + rng.normal(0, 0.05, (n, 1)), Q, C


def test_finds_a_real_signal_and_not_a_shuffled_one():
    X, Q, C = world()
    assert evaluate(X, Q, C, [0.25])["0.25"]["significant_gain"]
    shuffled = X[np.random.default_rng(1).permutation(len(X))]
    assert not evaluate(shuffled, Q, C, [0.25])["0.25"]["significant_gain"]


def test_escalation_pays_for_basic_as_well():
    X, Q, C = world()
    Q[:] = 1.0                  # nothing to gain, so routing can only add cost (the draft is charged)
    C[:, 0] = 0.1
    assert evaluate(X, Q, C, [1.0])["1.0"]["delta"] < 0
