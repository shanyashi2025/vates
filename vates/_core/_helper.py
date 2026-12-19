import logging
import os
import sys
from typing import Literal
from pathlib import Path


def get_environ() -> dict[Literal["COMPUTERNAME", "USERNAME", "USERDOMAIN", "INTERPRETER"], str | None]:
    return {
        "COMPUTERNAME": os.getenv("COMPUTERNAME"),
        "USERNAME": os.getenv("USERNAME"),
        "USERDOMAIN": os.getenv("USERDOMAIN"),
        "INTERPRETER": sys.executable,
    }


def search_file_in_dirs(filename: str, dirs: list[Path] | tuple[Path, ...]) -> list[Path | None]:
    """Return `list[Path]`: All matches per `dirs` order; `[None]` if no matches."""
    filepath = Path(filename)
    if filepath.is_absolute() and filepath.is_file():  # absolute path
        return [filepath]
    matches = []
    for directory in dirs:  # search in order
        filepath = (directory / filename).resolve()
        if filepath.is_file():
            matches.append(filepath)
    return matches if matches else [None]


class _MakeLoggerStreamHandler(logging.StreamHandler):
    pass


class ListHandler(logging.Handler):

    def __init__(self) -> None:
        super().__init__()
        self._logs: list[str] = []

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.createLock()

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self._logs.append(msg)

    @property
    def logs(self) -> list[str]:
        return self._logs


def make_logger(name: str, *, level=logging.INFO) -> tuple[logging.Logger, ListHandler]:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    formatter = logging.Formatter(fmt="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    if not any(isinstance(handler, _MakeLoggerStreamHandler) for handler in logger.handlers):
        stream_handler = _MakeLoggerStreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    list_handler = ListHandler()
    list_handler.setFormatter(formatter)
    logger.addHandler(list_handler)
    logger.propagate = False
    return logger, list_handler
