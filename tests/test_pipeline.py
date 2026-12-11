import numpy as np
import pytest

from bbo import DIMS, format_query, get_dataset, load_config, load_submissions, parse_query, suggest, validate_query

STARTER_N = {1: 10, 2: 10, 3: 15, 4: 30, 5: 20, 6: 20, 7: 30, 8: 40}


N_WEEKS = int(load_submissions()["week"].max())


def test_submissions_log_complete():
    s = load_submissions()
    assert sorted(s["week"].unique()) == list(range(1, N_WEEKS + 1))
    assert len(s) == 8 * N_WEEKS
    assert s.groupby("week")["function"].nunique().eq(8).all()
    for _, r in s.iterrows():
        assert len(r.x) == DIMS[r.function]


@pytest.mark.parametrize("fid", list(DIMS))
def test_dataset_shapes(fid):
    X, y = get_dataset(fid)
    assert X.shape == (STARTER_N[fid] + N_WEEKS, DIMS[fid])
    assert len(y) == len(X)
    X0, _ = get_dataset(fid, up_to_week=0)
    assert len(X0) == STARTER_N[fid]


def test_total_observations():
    assert sum(len(get_dataset(f)[1]) for f in DIMS) == 175 + 8 * N_WEEKS


def test_query_format_roundtrip():
    q = format_query([0.0, 1.0, 0.1234567])
    assert q == "0.000000-0.999999-0.123457"
    assert validate_query(q, 3)
    assert np.allclose(parse_query(q), [0, 0.999999, 0.123457])
    assert not validate_query("0.1-0.2", 2)
    assert not validate_query("1.000000-0.200000", 2)


def test_config_covers_all_functions():
    cfg = load_config()
    assert set(cfg) == set(DIMS)


@pytest.mark.parametrize("fid", [1, 5, 8])
def test_suggest_respects_constraints(fid):
    cfg = load_config()[fid]
    X, y = get_dataset(fid)
    r = suggest(fid, cfg, X, y, n_candidates=256, n_starts=2)
    assert validate_query(r["query"], DIMS[fid])
    for i, v in (cfg.get("fixed") or {}).items():
        assert r["x"][int(i)] == pytest.approx(v)


def test_suggest_is_deterministic():
    cfg = load_config()[4]
    X, y = get_dataset(4)
    a = suggest(4, cfg, X, y, n_candidates=256, n_starts=2)
    b = suggest(4, cfg, X, y, n_candidates=256, n_starts=2)
    assert a["query"] == b["query"]


def test_search_box_bounds_trust_region_and_fixed():
    from bbo.suggest import search_box
    from bbo.surrogate import Surrogate
    X, y = get_dataset(7)
    model = Surrogate(DIMS[7]).fit(X, y)
    cfg = {"bounds": [0.05, 0.95], "trust_region": {"centre": "best_observed", "radius": 0.1}, "fixed": {0: 0.0}}
    box = search_box(cfg, model, X, y)
    centre = X[int(np.argmax(y))]
    assert box[0].tolist() == [0.0, 0.0]                       # fixed wins over bounds
    assert np.all(box[1:, 0] >= 0.05 - 1e-12) and np.all(box[1:, 1] <= 0.95 + 1e-12)
    assert np.all(box[1:, 0] >= centre[1:] - 0.1 - 1e-12) and np.all(box[1:, 1] <= centre[1:] + 0.1 + 1e-12)


def test_f1_probe_stays_off_the_edges():
    cfg = load_config()[1]
    X, y = get_dataset(1, up_to_week=11)
    r = suggest(1, cfg, X, y, n_candidates=256, n_starts=2)
    assert np.all((r["x"] >= 0.05 - 1e-6) & (r["x"] <= 0.95 + 1e-6))


def test_acquisitions_increase_with_mean():
    from bbo.acquisition import ei, ucb
    mu = np.array([0.0, 0.5, 1.0]); sd = np.full(3, 0.2)
    assert np.all(np.diff(ucb(mu, sd, beta=1.0)) > 0)
    assert np.all(np.diff(ei(mu, sd, best=0.5)) > 0)
    assert np.all(ei(mu, sd, best=0.5) >= 0)


def test_noise_sd_matches_sklearn_scaling():
    from bbo.surrogate import Surrogate
    X, y = get_dataset(2)
    m = Surrogate(2).fit(X, y)
    assert m.noise_sd == pytest.approx(np.sqrt(m.gp.kernel_.k2.noise_level) * m.gp._y_train_std)


# ---- config checking -----------------------------------------------------------
import copy  # noqa: E402

from bbo import validate_config  # noqa: E402


def _cfg():
    return copy.deepcopy(load_config())


@pytest.mark.parametrize("fid, change, message", [
    (4, {"trust_regoin": {"radius": 0.1}}, "unknown key 'trust_regoin'"),
    (2, {"acquisition": "UCB"}, "acquisition must be one of"),
    (6, {"xi_frac": 0.1}, "'xi_frac' only applies"),
    (7, {"fixed": {6: 0.0}}, "fixed index 6 out of range"),
    (8, {"fixed": {4: 1.0}}, "fixed value 1.0 outside"),
    (1, {"bounds": [0.9, 0.1]}, "bounds must be"),
    (3, {"trust_region": {"centre": "best", "radius": 0.1}}, "centre must be"),
    (4, {"max_noise": 0}, "max_noise must be"),
    (5, {"reason": " "}, "needs a written reason"),
])
def test_validate_config_rejects(fid, change, message):
    cfg = _cfg()
    cfg[fid].update(change)
    with pytest.raises(ValueError, match=message):
        validate_config(cfg)


def test_validate_config_needs_all_functions():
    cfg = _cfg()
    del cfg[3]
    with pytest.raises(ValueError, match="exactly the functions"):
        validate_config(cfg)


# ---- noise cap -------------------------------------------------------------------
def test_max_noise_caps_fitted_noise():
    from bbo.surrogate import Surrogate
    X, y = get_dataset(4)
    free = Surrogate(4).fit(X, y)
    capped = Surrogate(4, max_noise=0.001).fit(X, y)
    assert free.noise_sd > 0.05                                  # F4's fitted noise absorbs misfit
    assert capped.noise_sd <= 0.001 * np.std(y) * (1 + 1e-6)


def test_max_noise_reaches_suggest():
    cfg = dict(load_config()[4], max_noise=0.001)
    X, y = get_dataset(4)
    r = suggest(4, cfg, X, y, n_candidates=128, n_starts=1)
    assert r["noise_sd"] <= 0.001 * np.std(y) * (1 + 1e-6)


# ---- recording results -------------------------------------------------------------
def _results(week_rows):
    import pandas as pd
    return pd.DataFrame(week_rows, columns=["function", "input", "output"])


def test_record_results_checks():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("record_results", Path(__file__).parents[1] / "scripts" / "record_results.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    log = load_submissions()
    nxt = int(log["week"].max()) + 1
    good = [(f, "-".join(["0.500000"] * DIMS[f]), 0.1) for f in DIMS]
    assert rr.check(_results(good), nxt, log) == []
    assert any("not the next week" in e for e in rr.check(_results(good), nxt - 1, log))
    assert any("exactly once" in e for e in rr.check(_results(good[:-1]), nxt, log))
    bad_dim = [(1, "0.500000", 0.1)] + good[1:]
    assert any("F1: input" in e for e in rr.check(_results(bad_dim), nxt, log))
    bad_out = good[:-1] + [(8, good[-1][1], float("nan"))]
    assert any("F8: output" in e for e in rr.check(_results(bad_out), nxt, log))


# ---- report ---------------------------------------------------------------------
def test_forecast_check_matches_logged_queries():
    from bbo.report import forecast_check
    fc = forecast_check()
    assert set(fc["week"]) >= {12}
    assert fc["as logged"].all()                  # every submitted query is the one whose forecast was logged


def test_final_answers_settles_f3_on_the_well_sampled_region():
    from bbo import model_options
    from bbo.report import final_answers
    from bbo.surrogate import Surrogate
    cfg = load_config()
    models = {f: Surrogate(DIMS[f], **model_options(cfg[f])).fit(*get_dataset(f)) for f in (3, 5)}
    fa = final_answers(models)
    assert float(fa.loc[3, "answer"].split("-")[2]) > 0.8              # x3 ~0.865, not the W5 point at 0.40
    assert fa.loc[5, "observed y"] == get_dataset(5)[1].max()           # deterministic: best measured value
