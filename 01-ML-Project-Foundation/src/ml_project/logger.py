import logging

from ml_project.config import settings


def setup_logger() -> logging.Logger:
    """ Configure and return the project logger. """

    settings.logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("ml_project")
    logger.setLevel(logging.INFO)

    # Avoid adding duplicate handlers.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File handler
    file_handler = logging.FileHandler(
        settings.log_path,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = setup_logger()