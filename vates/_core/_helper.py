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


class LogListHandler(logging.Handler):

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


def make_logger(name: str, *, level=logging.INFO, handler_fmt=None) -> tuple[logging.Logger, LogListHandler]:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    handler = LogListHandler()
    handler_fmt = handler_fmt or "%(asctime)s - [%(name)s] - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
    handler.setFormatter(logging.Formatter(handler_fmt))
    logger.addHandler(handler)
    return logger, handler
