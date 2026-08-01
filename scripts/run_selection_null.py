"""§12.1's permutation null for the §7.4 selection procedure (DESIGN.md §12.1).

Split out of `run_phase4.py` because it is the one exhibit in this project that
takes minutes rather than seconds: 500 draws x 12 configurations x a walk-forward
each. It is fully deterministic — draw `k` uses seed `k` — so the artifact it
writes is reproducible and `run_phase4.py` reuses it rather than recomputing.

    python scripts/run_selection_null.py            # 500 draws, as pre-registered
    python scripts/run_selection_null.py --draws 50 # a quick smoke run

**500 draws is pre-registered** in DESIGN.md v2.8, fixed before the test was run
so the count cannot be extended until the answer looks better (§2.4). A run with
fewer draws writes its count into the artifact and `run_phase4.py` refuses to
report it as the headline.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import build_validated_panel
from src.specification import SELECTION_NULL_DRAWS, selection_null_distribution


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=SELECTION_NULL_DRAWS)
    arguments = parser.parse_args()

    cfg = load_config()
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    built = build_validated_panel(cfg)
    print(f"Snapshots: {built.sources['prices']}, {built.sources['macro']} (SHA256 verified)")
    print(
        f"§12.1 permutation null: {arguments.draws} draws x 12 configurations, "
        "scored on the validation period."
    )
    if arguments.draws != SELECTION_NULL_DRAWS:
        print(
            f"WARNING: {arguments.draws} draws, not the pre-registered "
            f"{SELECTION_NULL_DRAWS}. This is a smoke run, not the exhibit."
        )

    started = time.time()

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            elapsed = time.time() - started
            rate = elapsed / done
            print(
                f"  {done:4d}/{total}  {elapsed / 60:5.1f} min elapsed, "
                f"{rate * (total - done) / 60:5.1f} min remaining",
                flush=True,
            )

    null = selection_null_distribution(
        built.monthly, cfg, n_draws=arguments.draws, progress=progress
    )
    null = null.assign(n_draws_requested=arguments.draws, pre_registered_draws=SELECTION_NULL_DRAWS)

    path = cfg.outputs_dir / "selection_null.csv"
    null.to_csv(path, index=False)
    print(f"\nWrote {path}: {len(null)} draws in {(time.time() - started) / 60:.1f} min")
    print(
        f"  max-of-twelve Sharpe: median {null.max_sharpe.median():+.3f}, "
        f"p90 {null.max_sharpe.quantile(0.90):+.3f}, "
        f"p95 {null.max_sharpe.quantile(0.95):+.3f}, "
        f"max {null.max_sharpe.max():+.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
