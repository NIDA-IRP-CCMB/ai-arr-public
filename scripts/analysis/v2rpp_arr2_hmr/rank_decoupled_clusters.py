"""Rank segmentally decoupled clusters in the active state."""

from ai_arr.clustering.decoupling import rank_segments_main
from ai_arr.clustering.run_results import FINAL_ACTIVE_RUN_ID


if __name__ == "__main__":
    rank_segments_main("active", FINAL_ACTIVE_RUN_ID)
