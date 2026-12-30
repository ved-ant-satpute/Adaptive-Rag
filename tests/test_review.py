import numpy as np
from adaptive_rag.ceiling import run_ceiling


def test_by_dataset_effects_add_up_and_leave_pooled_results_unchanged():
    rng = np.random.default_rng(0)
    n = 300
    ds = rng.integers(0, 2, n)
    hard = rng.integers(0, 2, n) * (ds == 1)          # only dataset 1 has anything to route
    Q = np.stack([hard == 0, hard == 1], 1).astype(float)
    C = np.tile([0.0, 1.0], (n, 1))
    X = hard[:, None] + rng.normal(0, 0.05, (n, 1))
    r = run_ceiling(Q, C, {"f": X}, [0.1], predictors=("ridge",), groups=ds)["0.1"]["routers"]["ridge:f"]
    by = r["by_dataset"]
    assert by["1"]["delta"] > 0.2 and abs(by["0"]["delta"]) < 0.02
    pooled = sum(v["n"] * v["delta"] for v in by.values()) / n
    assert abs(pooled - r["delta_vs_dataset_fixed"]) < 1e-9
    plain = run_ceiling(Q, C, {"f": X}, [0.1], predictors=("ridge",))["0.1"]["routers"]["ridge:f"]
    assert plain["reward"] == r["reward"] and plain["ci"] == r["ci"]
