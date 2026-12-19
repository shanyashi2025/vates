import logging
import os
import warnings
from dotenv import load_dotenv
from enum import Enum, auto

load_dotenv()


class CheckMode(Enum):
    IGNORE = auto()
    WARN = auto()
    RAISE = auto()

    def emit(self, message: str, /, errortype: type[Exception] = ValueError, stacklevel: int = 3,
             logger: logging.Logger | None = None) -> None:
        if self is CheckMode.IGNORE:
            return
        if self is CheckMode.RAISE:
            if logger:
                logger.error(message, stacklevel=stacklevel)
            raise errortype(message)
        if logger:
            logger.warning(message, stacklevel=stacklevel)
        else:
            warnings.warn(message, stacklevel=stacklevel)


GLOBAL_CHECK_MODE = CheckMode[os.getenv("VATES_GLOBAL_CHECK_MODE", "IGNORE").upper()]
