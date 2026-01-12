import sys
import logging

from pathlib import Path
from typing import Callable


def setup_logging(
    logger: logging.Logger, logging_path: Path | None, write_to_file=True
):
    """
    Logging Setup - Log to both console and a log file.
    Also Removes certain noisy logs.

    :param logging_path: Path to the output log file
    :type logging_path: Path
    :param logger: Logger from the main function.
    :type logger: logging.Logger
    """
    if write_to_file and logging_path is not None:
        logging.basicConfig(
            filename=logging_path,
            format="%(asctime)s [%(name)s: %(levelname)s] %(message)s (Line %(lineno)d)",
            datefmt="%m/%d/%Y %I:%M:%S %p",
            encoding="utf-8",
            filemode="w",
            level=logging.DEBUG,
        )
    else:
        logging.root.setLevel(logging.DEBUG)
    logger.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler(sys.stdout)
    consoleLogFormatter = logging.Formatter(
        "[%(name)s:%(lineno)d] [%(levelname)s] %(message)s",
        datefmt="%I:%M:%S %p",
    )
    stream_handler.setFormatter(consoleLogFormatter)
    stream_handler.setLevel(logging.INFO)  # What level do we want to see?
    logging.getLogger().addHandler(stream_handler)

    # Remove noisy log messages from other packages that log directly to the root logger.
    root_log_filter: Callable[[logging.LogRecord], bool] = lambda x: x.name != "root"
    # Remove GLTF warnings when creating new plants in Drake. (Technically also removes other warnings)
    drake_gltf_warning_filter: Callable[[logging.LogRecord], bool] = lambda log: not (
        log.name == "drake" and log.levelno == logging.WARNING
    )
    stream_handler.addFilter(root_log_filter)
    stream_handler.addFilter(drake_gltf_warning_filter)

    # Silence other noisy log sources outright
    logs_to_silence = [
        "matplotlib",
        "urllib3",
    ]
    for log_name in logs_to_silence:
        log_instance = logging.getLogger(log_name)
        log_instance.setLevel(logging.WARNING)
