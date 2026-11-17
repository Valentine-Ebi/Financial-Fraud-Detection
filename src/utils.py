
import logging

from .config import LOG_DIR


# Create the log directory if it does not exist
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "fraud_detection.log"


def setup_logger(name="fraud_detection"):
    """
    Configure and return a reusable project logger.
    """

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Prevent duplicate logging handlers
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Log messages to file
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8"
    )

    # Display log messages in the terminal
    console_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
