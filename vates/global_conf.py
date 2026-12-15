import os
import warnings
from dotenv import load_dotenv
from enum import Enum, auto

load_dotenv()


class CheckMode(Enum):
    IGNORE = auto()
    WARN = auto()
    RAISE = auto()

    def emit(self, message: str, /, errortype: type[Exception] = ValueError, stacklevel: int = 3) -> None:
        if self == CheckMode.IGNORE:
            return
        if self is CheckMode.RAISE:
            raise errortype(message)
        warnings.warn(message, stacklevel=stacklevel)


GLOBAL_CHECK_MODE = CheckMode[os.getenv("VATES_GLOBAL_CHECK_MODE", "IGNORE").upper()]
