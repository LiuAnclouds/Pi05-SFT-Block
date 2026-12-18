"""Non-blocking terminal keyboard reader and mode-aware hotkey bar renderer."""
from __future__ import annotations

import queue
import sys
from typing import Any

from piper_deploy.common.logging_utils import style, use_ansi_color

VALID_KEYS: frozenset[str] = frozenset(
    {"s", "enter", "v", "a", "t", "space", "p", "b", "n", "c", "f", "x", "r", "q"}
)


class KeyReader:
    """Unified non-blocking key reader merging POSIX TTY stdin and Web UI key queue."""

    def __init__(self, external_queue: queue.Queue[str] | None = None) -> None:
        """Initialize the keyboard reader.

        Args:
            external_queue: Optional thread-safe queue fed by the Web UI ``/api/key`` endpoint.
        """
        self._external_queue = external_queue
        self._fd: int | None = None
        self._old_attrs: Any = None

    def __enter__(self) -> "KeyReader":
        """Configure terminal cbreak mode when stdin is an interactive POSIX TTY."""
        if sys.stdin is not None and sys.stdin.isatty():
            try:
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = None
                self._old_attrs = None
        return self

    def __exit__(self, *exc: Any) -> None:
        """Restore terminal settings on exit."""
        if self._fd is not None and self._old_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._fd = None
        self._old_attrs = None

    @staticmethod
    def _normalize_raw(ch: str) -> str | None:
        """Normalize a raw keystroke character into a canonical command token."""
        if ch in ("\r", "\n"):
            return "enter"
        if ch == " ":
            return "space"
        low = ch.lower()
        return low if low in VALID_KEYS else None

    def poll(self) -> str | None:
        """Poll for one pending key command without blocking.

        Returns:
            Canonical key string (e.g. ``"s"``, ``"b"``, ``"n"``, ``"space"``) or ``None``.
        """
        if self._external_queue is not None:
            try:
                key = str(self._external_queue.get_nowait()).strip().lower()
                if key in VALID_KEYS:
                    return key
            except queue.Empty:
                pass
        if self._fd is not None:
            try:
                import select

                ready, _, _ = select.select([self._fd], [], [], 0.0)
                if ready:
                    ch = sys.stdin.read(1)
                    return self._normalize_raw(ch)
            except Exception:
                pass
        return None


def format_inline_keybar(
    *,
    enable_teacher: bool,
    paused: bool = False,
    intervening: bool = False,
    rlt_switch: bool = False,
    record_enabled: bool = False,
    color: bool | None = None,
) -> str:
    """Build a compact single-line hotkey bar reflecting active recording state.

    Hides save/discard keys (``[c]/[f]/[x]``) while ``record_enabled=False`` so
    pure VLA (``[s]``) and RL demo (``[n]``) prompts match actual active controls.

    Args:
        enable_teacher: Whether leader-arm teleoperation is enabled.
        paused: Whether execution is paused in place.
        intervening: Whether human teleoperation is currently active.
        rlt_switch: Whether Stage 2 RL is currently active.
        record_enabled: Whether ``[b]`` recording is currently active.
        color: Optional explicit ANSI color toggle.

    Returns:
        Formatted hotkey bar string.
    """
    c = use_ansi_color() if color is None else color
    if not enable_teacher:
        left = f"{style('[Space]Pause', '96', color=c)} | {style('[a]/[t]Disabled', '90', color=c)}"
    elif intervening:
        left = f"{style('[s]ResumeAI', '1;92', color=c)} | {style('[a]Align', '96', color=c)} | {style('[Space]Pause', '96', color=c)}"
    elif paused:
        left = f"{style('[t]Teach', '1;95', color=c)} | {style('[a]Align', '96', color=c)} | {style('[s]ResumeAI', '1;92', color=c)}"
    else:
        left = f"{style('[a]Align', '1;96', color=c)} | {style('[t]Teach', '95', color=c)} | {style('[Space]Pause', '96', color=c)}"

    if record_enabled:
        rec_tag = style("[b]Rec:ON ", "1;93", color=c) if rlt_switch else style("[v]VLA-Rec:ON ", "1;92", color=c)
        tail = (
            f"{style('[c]Success', '1;92', color=c)}/{style('[f]Fail', '91', color=c)}/"
            f"{style('[x]Discard', '93', color=c)}/{style('[q]Quit', '90', color=c)}"
        )
        return f"  Keys | {left} | {rec_tag} | {tail}"

    v_tag = style("[v]VLA-Rec", "92", color=c)
    b_tag = style("[b]RL-Rec", "93", color=c)
    n_tag = style("[n]RL-Demo:ON ", "1;96", color=c) if rlt_switch else style("[n]RL-Demo(NoSave)", "96", color=c)
    tail = (
        f"{style('[r]Home', '96', color=c)}/"
        f"{style('[x]StopDemo', '93', color=c)}/{style('[q]Quit', '90', color=c)}"
    )
    return f"  Keys | {left} | {v_tag} | {b_tag} | {n_tag} | {tail}"


def print_inline_keybar(**kwargs: Any) -> None:
    """Print :func:`format_inline_keybar` to stdout immediately."""
    print(format_inline_keybar(**kwargs), flush=True)
