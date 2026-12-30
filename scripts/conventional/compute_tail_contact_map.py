"""Write the tail-to-body contact shares and local maxima for active TREMD replica 46."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_arr.conf_analysis.contact_ratios import active_tail_contact_map
from ai_arr.conf_analysis.conventional import FIGURE_REPLICA, OUTPUT_DIR, STATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "contacts")
    args = parser.parse_args()

    table, maxima = active_tail_contact_map()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{STATES['active'].condition}_rep{FIGURE_REPLICA}_tail_body_contact"
    shares_path = args.out_dir / f"{prefix}_shares.csv"
    maxima_path = args.out_dir / f"{prefix}_maxima.csv"
    table.to_csv(shares_path)
    maxima.to_csv(maxima_path, index=False)
    print(f"wrote {shares_path} and {maxima_path}")


if __name__ == "__main__":
    main()
