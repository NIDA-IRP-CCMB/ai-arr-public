"""Rank segmentally decoupled clusters in the basal state."""

from ai_arr.clustering.decoupling import rank_segments_main
from ai_arr.clustering.run_results import FINAL_BASAL_RUN_ID


if __name__ == "__main__":
    rank_segments_main("basal", FINAL_BASAL_RUN_ID)
