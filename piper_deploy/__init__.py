"""Piper-RLT real-world deployment and online Stage 2 RL package.

Modules are layered along a strict dependency DAG to prevent circular imports:
    config -> common -> {server, client, training}
"""
from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
