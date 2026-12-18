from __future__ import annotations

from collections import deque
import logging
import os
import sys
import threading
import time
from typing import Any

OK_LEVEL = 25
logging.addLevelName(OK_LEVEL, "OK")

VALID_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "OK": OK_LEVEL,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

NOISY_LOGGERS: tuple[str, ...] = (
    "urllib3",
    "httpx",
    "httpcore",
    "matplotlib",
    "PIL",
    "websockets",
    "werkzeug",
)


def parse_log_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    normalized = str(level).strip().upper()
    if normalized not in VALID_LEVELS:
        valid = ", ".join(VALID_LEVELS)
        raise ValueError(f"Invalid log level {level!r}; expected one of: {valid}")
    return VALID_LEVELS[normalized]


def use_ansi_color() -> bool:
    # 遵循 NO_COLOR 与非 TTY 检测，管道重定向时自动去除 ANSI 转义码
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR") == "1":
        return True
    return bool(sys.stderr is not None and sys.stderr.isatty())


def style(text: str, ansi: str, *, color: bool | None = None) -> str:
    enabled = use_ansi_color() if color is None else color
    return f"\033[{ansi}m{text}\033[0m" if enabled else text


class ColorLogFormatter(logging.Formatter):
    # 固定列宽：HH:MM:SS | LEVEL    | module     | message
    LEVEL_COLORS: dict[int, str] = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        OK_LEVEL: "\033[1;32m",
        logging.WARNING: "\033[1;33m",
        logging.ERROR: "\033[1;31m",
        logging.CRITICAL: "\033[1;41m",
    }
    RESET = "\033[0m"
    DIM = "\033[90m"

    def __init__(self, *, color: bool | None = None) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.color = use_ansi_color() if color is None else color

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        level_name = "OK" if record.levelno == OK_LEVEL else record.levelname
        level_col = f"{level_name:<8}"
        mod_raw = record.name.split(".")[-1] if record.name and record.name != "root" else "app"
        mod_col = f"{mod_raw:<10}"[:10]
        message = record.getMessage()

        if self.color:
            ansi = self.LEVEL_COLORS.get(record.levelno, "")
            line = f"{self.DIM}{timestamp}{self.RESET} | {ansi}{level_col}{self.RESET} | {mod_col} | {message}"
        else:
            line = f"{timestamp} | {level_col} | {mod_col} | {message}"

        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


class RingLogHandler(logging.Handler):
    def __init__(self, maxlen: int = 200) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=int(maxlen))

    def emit(self, record: logging.LogRecord) -> None:
        ts_struct = time.localtime(record.created)
        ts = f"{time.strftime('%H:%M:%S', ts_struct)}.{int(record.msecs):03d}"
        entry = {
            "ts": ts,
            "level": record.levelname,
            "msg": record.getMessage(),
        }
        with self._lock:
            self._entries.append(entry)

    def recent(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._entries)
        return items[-int(limit) :] if limit > 0 else []


def setup_logging(
    level: int | str = logging.INFO,
    extra_handlers: list[logging.Handler] | None = None,
) -> logging.Logger:
    numeric_level = parse_log_level(level)
    root = logging.getLogger()
    root.handlers.clear()
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(ColorLogFormatter())
    root.addHandler(stream_handler)
    if extra_handlers:
        for handler in extra_handlers:
            root.addHandler(handler)
    root.setLevel(numeric_level)
    for noisy in NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return root


def log_ok(msg: str, *args: Any, logger: logging.Logger | None = None) -> None:
    target = logger or logging.getLogger("piper_deploy")
    target.log(OK_LEVEL, msg, *args)
