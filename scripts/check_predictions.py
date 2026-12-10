"""Check that the latest week in data/predictions_log.csv is reproduced by the current code, data and config.

    python scripts/check_predictions.py            # exits 1 if any logged query differs

Run after editing config.yaml or the code: if this fails, either the change was unintended
or the week's queries need re-logging with `scripts/suggest_next.py --week N --log`.
"""
import sys

import pandas as pd

from bbo import get_dataset, load_config, suggest
from bbo.data import DATA_DIR


def main() -> int:
    log = pd.read_csv(DATA_DIR / "predictions_log.csv", dtype={"query": str})
    week = int(log["week"].max())
    cfg = load_config()
    bad = 0
    for _, row in log[log["week"] == week].iterrows():
        fid = int(row["function"])
        X, y = get_dataset(fid, up_to_week=week - 1)
        q = suggest(fid, cfg[fid], X, y)["query"]
        ok = q == row["query"]
        bad += not ok
        print(f"W{week} F{fid}  {'ok  ' if ok else 'DIFF'}  logged {row['query']}" + ("" if ok else f"  now {q}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
