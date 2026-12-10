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
