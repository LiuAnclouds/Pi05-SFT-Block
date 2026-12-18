from __future__ import annotations

import logging
import os
import sys

OK_LEVEL = 25
logging.addLevelName(OK_LEVEL, "OK")

VALID_LOG_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "OK": OK_LEVEL,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

LEVEL_COLORS: dict[int, str] = {
    logging.DEBUG: "\033[2m",
    logging.INFO: "\033[36m",
    OK_LEVEL: "\033[32m",
    logging.WARNING: "\033[33m",
    logging.ERROR: "\033[31m",
    logging.CRITICAL: "\033[1;31m",
}
ANSI_RESET = "\033[0m"
ANSI_DIM = "\033[2m"

NOISY_THIRD_PARTY_LOGGERS = (
    "urllib3",
    "httpx",
    "websockets",
    "matplotlib",
    "PIL",
    "filelock",
    "datasets",
    "huggingface_hub",
)


def parse_log_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    normalized = str(level).strip().upper()
    if normalized not in VALID_LOG_LEVELS:
        allowed = ", ".join(VALID_LOG_LEVELS)
        raise ValueError(f"Invalid log level {level!r}; expected one of: {allowed}")
    return VALID_LOG_LEVELS[normalized]


def should_use_color(stream: object | None = None) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    term = os.environ.get("TERM", "")
    if term.lower() == "dumb":
        return False
    target = stream if stream is not None else sys.stderr
    isatty = getattr(target, "isatty", None)
    return bool(isatty and isatty())


class ColorLogFormatter(logging.Formatter):
    def __init__(self, *, color: bool | None = None) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.color = should_use_color(sys.stderr) if color is None else bool(color)

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, self.datefmt)
        lvl = record.levelname
        mod = record.name.split(".")[-1] if record.name and record.name != "root" else "dagger"
        mod = mod[:10].ljust(10)
        msg = record.getMessage()
        if record.exc_info:
            msg = f"{msg}\n{self.formatException(record.exc_info)}"
        if not self.color:
            return f"{ts} | {lvl:<8} | {mod} | {msg}"
        col = LEVEL_COLORS.get(record.levelno, "")
        return f"{ANSI_DIM}{ts}{ANSI_RESET} | {col}{lvl:<8}{ANSI_RESET} | {ANSI_DIM}{mod}{ANSI_RESET} | {msg}"


def setup_logging(level: int | str = logging.INFO, *, color: bool | None = None) -> logging.Logger:
    resolved = parse_log_level(level)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(ColorLogFormatter(color=color))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(resolved)
    for name in NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    return root


def log_ok(msg: str, *args: object, logger_name: str = "piper_dagger") -> None:
    logging.getLogger(logger_name).log(OK_LEVEL, msg, *args)
