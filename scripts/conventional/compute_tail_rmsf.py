"""Write the C-alpha RMSF of the tail in basal TREMD replica 46."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_arr.conf_analysis.conventional import FIGURE_REPLICA, OUTPUT_DIR, STATES
from ai_arr.conf_analysis.tail_rmsf import basal_tail_rmsf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "rmsf")
    args = parser.parse_args()

    data, record = basal_tail_rmsf()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{STATES['basal'].condition}_rep{FIGURE_REPLICA}_tail_rmsf.csv"
    data.to_csv(path, index=False)
    print(f"aligned in {len(record.counts)} rounds on residues {record.final_body}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
