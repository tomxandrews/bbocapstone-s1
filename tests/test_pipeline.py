import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbo import DIMS, format_query, get_dataset, load_config, load_submissions, parse_query, suggest, validate_query  # noqa: E402

STARTER_N = {1: 10, 2: 10, 3: 15, 4: 30, 5: 20, 6: 20, 7: 30, 8: 40}


def test_submissions_log_complete():
    s = load_submissions()
    assert len(s) == 88
    assert s.groupby("week")["function"].nunique().eq(8).all()
    for _, r in s.iterrows():
        assert len(r.x) == DIMS[r.function]


@pytest.mark.parametrize("fid", list(DIMS))
def test_dataset_shapes(fid):
    X, y = get_dataset(fid)
    assert X.shape == (STARTER_N[fid] + 11, DIMS[fid])
    assert len(y) == len(X)
    X0, _ = get_dataset(fid, up_to_week=0)
    assert len(X0) == STARTER_N[fid]


def test_total_observations():
    assert sum(len(get_dataset(f)[1]) for f in DIMS) == 263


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
