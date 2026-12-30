"""Factory for the proposed method, baselines and ablations (Table 4.4, Sec. 4.5.3)."""
from __future__ import annotations
import copy
import numpy as np
from .types import Tier
from .controllers import FixedController, HeuristicController, SoftmaxController, N_TIERS
from .pipeline import AdaptivePipeline, PipelineConfig
from .tiers import TierConfig
from .train import train_controller, label_best_tier


def _cfg(base: PipelineConfig, **kw) -> PipelineConfig:
    c = copy.deepcopy(base)
    for k, v in kw.items():
        if k == "use_llm_filter":
            c.tiers.use_llm_filter = v
        else:
            setattr(c, k, v)
    return c


def fixed_pipelines(retriever, llm, base: PipelineConfig):
    cfg = _cfg(base, use_stop_loop=False)
    return {int(t): AdaptivePipeline(retriever, llm, FixedController(t), cfg) for t in Tier}


def build_baselines(retriever, llm, base: PipelineConfig, train_items=None):
    cfg1 = _cfg(base, use_stop_loop=False)
    out = {f"fixed_{t.name.lower()}": p for t, p in
           ((Tier(k), v) for k, v in fixed_pipelines(retriever, llm, base).items())}
    out["heuristic_routing"] = AdaptivePipeline(retriever, llm, HeuristicController(), cfg1)
    out["heuristic_with_stop_loop"] = AdaptivePipeline(retriever, llm, HeuristicController(), base)  # fallback controller
    if train_items is not None:
        # Adaptive-RAG-style: supervised complexity classifier, one-shot routing, no cost objective.
        router = SoftmaxController(base.max_rounds, base.budget)
        fx = fixed_pipelines(retriever, llm, base)
        y = label_best_tier(fx, train_items)
        probe = AdaptivePipeline(retriever, llm, router, cfg1)
        X = np.stack([router.phi(_state0(probe, it.question)) for it in train_items])
        router.fit_supervised(X, y)
        out["adaptive_rag_style"] = AdaptivePipeline(retriever, llm, router, cfg1)
    return out


def _state0(pipeline, q):
    from .types import State
    return State(q, pipeline.analyzer(q), [], 0.0, 0, None, 0)


def train_proposed(retriever, llm, base: PipelineConfig, lam, train_items, val_items,
                   mask_complexity=False, use_stop_loop=True, use_llm_filter=True,
                   epochs=30, seed=0, verbose=False):
    cfg = _cfg(base, lam=lam, use_stop_loop=use_stop_loop, use_llm_filter=use_llm_filter)
    ctrl = SoftmaxController(cfg.max_rounds, cfg.budget, mask_complexity=mask_complexity, seed=seed)
    pipe = AdaptivePipeline(retriever, llm, ctrl, cfg)
    hist, _ = train_controller(pipe, train_items, val_items, epochs=epochs, seed=seed, verbose=verbose)
    return pipe, hist


# ---- extensions (Stage-I gap analysis, Nov 2026) --------------------------------------
from .controllers import LambdaConditionedController
from .voc import VoCModel, collect_voc_data


def build_mlp_router(retriever, llm, base, lam_grid, train_items, stop_rule="stability", tau=0.25, embedder=None,
                     probe_first=False, single_shot=False, hidden=32, mask_complexity=False, seed=0):
    """Non-linear (one hidden layer) lambda-conditioned router trained by soft-target distillation only."""
    from .controllers import MLPController
    cfg = _cfg(base, stop_rule=stop_rule, probe_first=probe_first, use_stop_loop=(base.use_stop_loop and not single_shot))
    ctrl = MLPController(cfg.max_rounds, cfg.budget, lam_max=max(lam_grid), hidden=hidden, mask_complexity=mask_complexity, seed=seed)
    pipe = AdaptivePipeline(retriever, llm, ctrl, cfg)
    pipe.embedder = embedder
    warm_start_conditioned(pipe, fixed_pipelines(retriever, llm, base), train_items, list(lam_grid), epochs=400, tau=tau)
    return pipe


def build_gain_router(retriever, llm, base, train_items, embedder=None, probe_first=False, predictor="ridge", stop_rule="stability", hidden=False):
    """Gain-regression router (see controllers.GainRouterController): fit on the training split, lambda chosen at inference."""
    from .controllers import GainRouterController, gain_features
    from .ceiling import FITTERS
    from .types import State
    from .embedding import QueryEmbedder
    from . import prompts as Pr
    cfg = _cfg(base, stop_rule=stop_rule, probe_first=probe_first, use_stop_loop=False, probe_hidden=hidden)
    pipe = AdaptivePipeline(retriever, llm, FixedController(Tier.BASIC), cfg)
    if hidden:      # cheap prompt-only probe: PCA of the LLM's own hidden state of the question (fit on TRAINING questions only)
        H = np.stack([llm.hidden(Pr.answer_prompt(it.question, [])).vec for it in train_items])
        embedder = QueryEmbedder(None).fit_vectors(H)
    pipe.embedder = embedder
    fx = fixed_pipelines(retriever, llm, base)
    Q, C, X = np.zeros((len(train_items), N_TIERS)), np.zeros((len(train_items), N_TIERS)), []
    for i, it in enumerate(train_items):
        for t in range(N_TIERS):
            e = fx[t].run(it.question, it.gold)
            Q[i, t], C[i, t] = e.quality, e.cost
        nqc, conf = pipe.probe_features(it.question) if probe_first else (0.0, 0.0)
        if hidden:
            emb = embedder.project(llm.hidden(Pr.answer_prompt(it.question, [])).vec)
        else:
            emb = embedder.transform(it.question) if embedder is not None else None
        X.append(gain_features(State(it.question, pipe.analyzer(it.question), [], 0.0, 0, None, 0, 0.0, nqc, conf, emb)))
    pipe.controller = GainRouterController(FITTERS[predictor](np.stack(X), Q), C.mean(0))
    return pipe


def build_ladder(retriever, llm, base, train_items, val_items, lam_grid, rungs=(Tier.DIRECT, Tier.BASIC), n_tau=9):
    """Confidence-gated cascade. Thresholds per lambda are chosen on the VALIDATION split from quantiles of the training
    set's no-retrieval confidences (plus 'never stop' / 'always stop'); the test split is never touched."""
    from .controllers import LadderController
    from . import prompts as Pr
    from .decision import DecisionConfig
    from .train import evaluate_reward
    cfg = _cfg(base, stop_rule="stability")
    cfg.decision = DecisionConfig(**{**cfg.decision.__dict__, "defer_to_controller": True})
    ctrl = LadderController(rungs)
    pipe = AdaptivePipeline(retriever, llm, ctrl, cfg)
    confs = [llm.generate(Pr.answer_prompt(it.question, []), 32).logprob for it in train_items]
    confs = np.array([c for c in confs if c is not None], dtype=float)
    cands = [-1e9] + (list(np.quantile(confs, np.linspace(0.05, 0.95, n_tau))) if len(confs) else []) + [1e9]
    for lam in lam_grid:
        best = (-np.inf, cands[0])
        for tau in cands:
            ctrl.taus[lam] = float(tau)
            r, _ = evaluate_reward(pipe, val_items, [lam])
            if r > best[0] + 1e-12:
                best = (r, float(tau))
        ctrl.taus[lam] = best[1]
    return pipe


def warm_start_conditioned(pipe, fixed, items, lam_grid, epochs=300, tau=0.25):
    """Supervised initialisation of a lambda-conditioned controller from the cost-aware utility of every tier.

    For every training query q and lambda: U_t = Q_t - lambda*C_t (from the fixed pipelines); target = Boltzmann
    soft label pi*(t|q) ~ exp(U_t / tau) (Forge-style entropy-regularised optimum). Soft targets avoid the collapse seen
    with hard 'argmax, ties -> cheapest' labels, where most queries tie and the policy learns 'always Basic'.
    REINFORCE then fine-tunes; validation selection keeps the better policy. With cfg.probe_first the NQC / draft-confidence
    probe values are part of the state features."""
    from .types import State
    ctrl = pipe.controller
    Q, C = np.zeros((len(items), N_TIERS)), np.zeros((len(items), N_TIERS))
    for i, it in enumerate(items):
        for t in range(N_TIERS):
            e = fixed[t].run(it.question, it.gold)
            Q[i, t], C[i, t] = e.quality, e.cost
    X, Y = [], []
    for i, it in enumerate(items):
        c = pipe.analyzer(it.question)
        nqc, conf = pipe.probe_features(it.question) if pipe.cfg.probe_first else (0.0, 0.0)
        for lam in lam_grid:
            U = (Q[i] - lam * C[i]) / tau
            P_ = np.exp(U - U.max()); P_ /= P_.sum()
            emb = pipe.embedder.transform(it.question) if getattr(pipe, "embedder", None) is not None else None
            X.append(ctrl.phi(State(it.question, c, [], 0.0, 0, None, 0, float(lam), nqc, conf, emb)))
            Y.append(P_)
    Y = np.stack(Y)
    ctrl.fit_supervised(np.stack(X), Y, epochs=epochs)
    return np.bincount(Y.argmax(1), minlength=N_TIERS) / len(Y)       # label mix (argmax of the soft targets), for reporting


def train_conditioned(retriever, llm, base: PipelineConfig, lam_grid, train_items, val_items,
                      epochs=30, seed=0, verbose=False, batch=48, voc=None, stop_rule="heuristic",
                      warm_start=True, mask_complexity=False, tau=0.25, probe_first=False, single_shot=False, embedder=None):
    """ONE lambda-conditioned controller trained over lam_grid; set lambda at inference via pipe.run(lam=...).
    warm_start: initialise from reward-optimal tier labels (see warm_start_conditioned) before REINFORCE."""
    cfg = _cfg(base, stop_rule=stop_rule, probe_first=probe_first, use_stop_loop=(base.use_stop_loop and not single_shot))
    ctrl = LambdaConditionedController(cfg.max_rounds, cfg.budget, lam_max=max(lam_grid), mask_complexity=mask_complexity, seed=seed)
    pipe = AdaptivePipeline(retriever, llm, ctrl, cfg, voc=voc)
    pipe.embedder = embedder
    if warm_start:
        mix = warm_start_conditioned(pipe, fixed_pipelines(retriever, llm, base), train_items, list(lam_grid), tau=tau)
        if verbose:
            print("warm-start label mix (Direct/Basic/Moderate/Multi):", np.round(mix, 3))
    from .train import train_controller as _tc
    hist, _ = _tc(pipe, train_items, val_items, epochs=epochs, batch=batch, seed=seed,
                  verbose=verbose, lam_grid=list(lam_grid))
    return pipe, hist


def fit_voc(retriever, llm, base: PipelineConfig, items, seed=0, ridge=1.0):
    X, dq, dc = collect_voc_data(retriever, llm, items, base, seed=seed)
    return VoCModel(base.max_rounds, base.budget, ridge).fit(X, dq, dc), (X, dq, dc)


def with_stop_rule(pipe: AdaptivePipeline, rule: str, voc=None) -> AdaptivePipeline:
    """Same controller, different stopping rule (stopping-rule ablation). Note: the controller was
    trained under its original rule; retrain per rule for the final paper."""
    cfg = _cfg(pipe.cfg, stop_rule=rule, use_stop_loop=True)
    return AdaptivePipeline(pipe.retriever, pipe.llm, pipe.controller, cfg, voc=voc or pipe.voc)


def calibrate_cost_config(retriever, llm, base: PipelineConfig, items, n=20, health_check=True):
    """Set each cost scale to the MEAN raw usage of the deepest single tier (Multi-Agent) on n queries,
    so that one 'cost unit' = the average price of a full Multi-Agent run. Report these scales in the paper."""
    from .cost import CostConfig
    pipe = fixed_pipelines(retriever, llm, base)[int(Tier.MULTI)]
    eps = [pipe.run(it.question, it.gold) for it in items[:n]]
    mean = lambda k: float(np.mean([e.cost_raw[k] for e in eps]))
    if health_check and (mean('retrieval_calls') < 1.2 or mean('agent_calls') < 1.0):
        raise RuntimeError(
            f"Multi-Agent tier looks broken (mean retrieval calls={mean('retrieval_calls'):.2f}, agent calls={mean('agent_calls'):.2f}): "
            "the planner is probably not producing search queries. Run --stage diagnose and send me the output. "
            "Refusing to calibrate costs on a broken tier.")
    scales = {"agent": max(mean("agent_calls"), 1.0), "retrieval": max(mean("retrieval_calls"), 1.0),
              "tokens": max(mean("tokens"), 1.0), "latency": max(mean("latency_s"), 1e-3)}
    return CostConfig(weights=dict(base.cost.weights), scales=scales)
