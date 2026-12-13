import os
import warnings
from dotenv import load_dotenv
from enum import Enum, auto

load_dotenv()


class CheckMode(Enum):
    BYPASS = auto()
    WARN = auto()
    ERROR = auto()

    def emit(self, message: str, /, errortype: type[Exception] = ValueError, stacklevel: int = 3) -> None:
        if self == CheckMode.BYPASS:
            return
        if self is CheckMode.ERROR:
            raise errortype(message)
        warnings.warn(message, stacklevel=stacklevel)


GLOBAL_CHECK_MODE = CheckMode[os.getenv("VATES_GLOBAL_CHECK_MODE", "BYPASS").upper()]
