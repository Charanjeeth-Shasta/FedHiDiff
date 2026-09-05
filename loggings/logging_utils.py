"""
Logging setup shared across all phases: a plain-text logger writing to both
stdout and a log file, plus an optional TensorBoard writer.
"""
import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(
    name: str,
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create (or fetch) a logger that writes to stdout and, if log_dir is
    given, to <log_dir>/<name>.log as well.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured, avoid duplicate handlers

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(log_dir) / f"{name}.log")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def get_tb_writer(log_dir: str, run_name: str):
    """Lazily import torch.utils.tensorboard so environments without it
    installed don't fail at import time — only when actually requested."""
    from torch.utils.tensorboard import SummaryWriter

    path = Path(log_dir) / run_name
    path.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(path))
