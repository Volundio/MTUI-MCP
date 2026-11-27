"""Pytest configuration: keep skill/script folders free of stray `__pycache__` bytecode."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True
