import numpy as np
from adaptive_rag.ceiling import run_ceiling


def world(n=600):
    rng = np.random.default_rng(0)
    ds = rng.integers(0, 2, n)          # dataset id
    hard = rng.integers(0, 2, n)        # varies INSIDE each dataset
    C = np.tile([0.0, 1.0], (n, 1))
    return rng, ds, hard, C


def run(X, Q, C, ds, **kw):
    r = run_ceiling(Q, C, {"f": X}, [0.1], predictors=("ridge",), groups=ds, **kw)["0.1"]
    return r["routers"]["ridge:f"]


def test_recognising_the_dataset_is_not_counted_as_routing():
    rng, ds, _, C = world()
    Q = np.stack([ds == 0, ds == 1], 1).astype(float)
    r = run(ds[:, None] + rng.normal(0, 0.05, (len(ds), 1)), Q, C, ds)
    assert r["delta_vs_best_fixed"] > 0.2 and not r["beats_dataset_fixed"]


def test_routing_inside_a_dataset_is_counted_and_feature_cost_is_charged():
    rng, ds, hard, C = world()
    Q = np.stack([hard == 0, hard == 1], 1).astype(float)
    X = hard[:, None] + rng.normal(0, 0.05, (len(ds), 1))
    assert run(X, Q, C, ds)["beats_dataset_fixed"]
    assert not run(X, Q, C, ds, extra={"f": np.full((len(ds), 2), 9.0)})["beats_dataset_fixed"]
