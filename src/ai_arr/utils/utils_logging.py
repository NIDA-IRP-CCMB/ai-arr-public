# core/utils_logging.py
import logging
import os

def setup_logging(log_path: str):
    """
    Sets up logging to a specified file and also to stdout.
    Prevents duplicate handlers by using force=True (Python 3.8+).
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        filemode='w',
        force=True
    )

    logging.getLogger().addHandler(logging.StreamHandler())
    logging.info(f"Logging initialized → {log_path}")
