"""Runtime configuration and auto-discovery for manga-translator-ui."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("mtui_mcp.config")

_REPO_DOTENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _read_repo_dotenv(dotenv_path: Optional[Path] = None) -> dict[str, str]:
    """Read simple ``KEY=VALUE`` pairs from the repo-local ``.env`` file if present."""
    target = _REPO_DOTENV_PATH if dotenv_path is None else dotenv_path
    try:
        if not target.is_file():
            return {}
        raw_text = target.read_text(encoding="utf-8-sig")
    except OSError:
        return {}

    parsed: dict[str, str] = {}
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and "=" in line[7:]:
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        parsed[key] = val
    return parsed


def _is_valid_mtui_root(path: Path) -> bool:
    """Return True if ``path`` looks like a manga-translator-ui root directory."""
    try:
        return (
            path.is_dir()
            and (path / "manga_translator" / "__init__.py").is_file()
            and (path / "manga_translator" / "manga_translator.py").is_file()
        )
    except OSError:
        return False


def _score_heuristic_mtui_root(root: Path, candidate_index: int) -> tuple[bool, bool, bool, int]:
    """Rank automatic fallback `manga-translator-ui` roots by runtime readiness (tie-breaking by original order)."""
    if sys.platform == "win32":
        py_rels = (
            ".venv/Scripts/python.exe",
            "env/python.exe",
            "env/Scripts/python.exe",
            "python/python.exe",
            "runtime/python.exe",
        )
    else:
        py_rels = (".venv/bin/python", "env/bin/python")

    has_venv_python = False
    for rel in py_rels:
        try:
            if (root / rel).is_file():
                has_venv_python = True
                break
        except OSError:
            continue

    has_yuzumarker_models = False
    try:
        mdir = root / "models" / "yuzumarker"
        if (mdir / "font-labels-ex.json").is_file():
            has_yuzumarker_models = any(p.stat().st_size > 300_000_000 for p in mdir.glob("*.ckpt"))
    except OSError:
        has_yuzumarker_models = False

    font_count = 0
    try:
        fdir = root / "fonts"
        if fdir.is_dir():
            for entry in fdir.iterdir():
                if entry.is_file() and entry.suffix.lower() in (".ttf", ".otf", ".ttc", ".otc"):
                    font_count += 1
                    if font_count >= 20:
                        break
    except OSError:
        font_count = 0

    return (has_venv_python, has_yuzumarker_models, font_count >= 20, -candidate_index)


def _discover_mtui_root(explicit: Optional[str] = None) -> Optional[Path]:
    priority_candidates: list[Path] = []
    if explicit:
        priority_candidates.append(Path(explicit).expanduser())

    for env_key in ("MTUI_ROOT", "MANGA_TRANSLATOR_UI_ROOT", "MANGA_TRANSLATOR_ROOT"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            priority_candidates.append(Path(env_val).expanduser())

    dotenv_vals = _read_repo_dotenv()
    for env_key in ("MTUI_ROOT", "MANGA_TRANSLATOR_UI_ROOT", "MANGA_TRANSLATOR_ROOT"):
        dotenv_val = dotenv_vals.get(env_key, "").strip()
        if dotenv_val:
            priority_candidates.append(Path(dotenv_val).expanduser())

    seen: set[str] = set()
    for candidate in priority_candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        norm = os.path.normcase(str(resolved))
        if norm in seen:
            continue
        seen.add(norm)
        if _is_valid_mtui_root(resolved):
            return resolved

    # Common relative and standard installation locations on Windows/macOS/Linux
    cwd = Path.cwd()
    repo_parent = Path(__file__).resolve().parents[3]
    heuristic_candidates = [
        cwd,
        cwd / "manga-translator-ui",
        Path("D:/Github_Open/manga-translator-ui"),
        cwd.parent / "manga-translator-ui",
        repo_parent / "manga-translator-ui",
        Path("D:/manga-translator-ui"),
        Path("C:/manga-translator-ui"),
        Path.home() / "manga-translator-ui",
        Path.home() / "Projects" / "manga-translator-ui",
        Path.home() / "github" / "manga-translator-ui",
    ]

    valid_heuristics: list[tuple[int, Path]] = []
    for idx, candidate in enumerate(heuristic_candidates):
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        norm = os.path.normcase(str(resolved))
        if norm in seen:
            continue
        seen.add(norm)
        if _is_valid_mtui_root(resolved):
            valid_heuristics.append((idx, resolved))

    if not valid_heuristics:
        return None
    if len(valid_heuristics) == 1:
        return valid_heuristics[0][1]
    return max(valid_heuristics, key=lambda item: _score_heuristic_mtui_root(item[1], item[0]))[1]


def _discover_mtui_python(mtui_root: Optional[Path], explicit: Optional[str] = None) -> Optional[Path]:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())

    env_py = os.environ.get("MTUI_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py).expanduser())

    dotenv_py = _read_repo_dotenv().get("MTUI_PYTHON", "").strip()
    if dotenv_py:
        candidates.append(Path(dotenv_py).expanduser())

    if mtui_root is not None:
        if sys.platform == "win32":
            candidates.extend(
                [
                    mtui_root / ".venv" / "Scripts" / "python.exe",
                    mtui_root / "env" / "python.exe",
                    mtui_root / "env" / "Scripts" / "python.exe",
                    mtui_root / "python" / "python.exe",
                    mtui_root / "runtime" / "python.exe",
                ]
            )
        else:
            candidates.extend(
                [
                    mtui_root / ".venv" / "bin" / "python",
                    mtui_root / "env" / "bin" / "python",
                ]
            )

    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


@dataclass
class MtuiRuntimeSettings:
    """Resolved runtime paths and settings for manga-translator-ui."""

    mtui_root: Optional[Path] = None
    mtui_python: Optional[Path] = None
    worker_idle_timeout_sec: int = 600
    auto_backup_on_first_edit: bool = True
    return_inline_images_default: bool = True
    max_inline_image_edge: int = 1800
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def refresh(
        self,
        mtui_root: Optional[str] = None,
        mtui_python: Optional[str] = None,
    ) -> None:
        with self._lock:
            resolved_root = _discover_mtui_root(mtui_root)
            if resolved_root is not None or mtui_root is not None:
                self.mtui_root = resolved_root
            resolved_py = _discover_mtui_python(self.mtui_root, mtui_python)
            if resolved_py is not None or mtui_python is not None:
                self.mtui_python = resolved_py

    @property
    def is_engine_available(self) -> bool:
        return (
            self.mtui_root is not None
            and self.mtui_root.is_dir()
            and self.mtui_python is not None
            and self.mtui_python.is_file()
        )

    @property
    def fonts_dir(self) -> Optional[Path]:
        if self.mtui_root is None:
            return None
        p = self.mtui_root / "fonts"
        return p if p.is_dir() else None

    @property
    def dict_dir(self) -> Optional[Path]:
        if self.mtui_root is None:
            return None
        p = self.mtui_root / "dict"
        return p if p.is_dir() else None

    @property
    def config_dir(self) -> Optional[Path]:
        if self.mtui_root is None:
            return None
        p = self.mtui_root / "config"
        return p if p.is_dir() else None

    def get_user_config_path(self) -> Optional[Path]:
        cfg_dir = self.config_dir
        if cfg_dir is None:
            return None
        user_cfg = cfg_dir / "config.json"
        if user_cfg.is_file():
            return user_cfg
        example_cfg = cfg_dir / "config-example.json"
        if example_cfg.is_file():
            return example_cfg
        return None

    def load_mtui_config_dict(self) -> dict[str, Any]:
        """Load manga-translator-ui's active config.json (or config-example.json)."""
        cfg_path = self.get_user_config_path()
        if cfg_path is None:
            return {}
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed to parse MTUI config %s: %s", cfg_path, exc)
            return {}


_RUNTIME_SETTINGS: Optional[MtuiRuntimeSettings] = None
_SETTINGS_LOCK = threading.Lock()


def get_runtime_settings() -> MtuiRuntimeSettings:
    global _RUNTIME_SETTINGS
    if _RUNTIME_SETTINGS is None:
        with _SETTINGS_LOCK:
            if _RUNTIME_SETTINGS is None:
                settings = MtuiRuntimeSettings()
                settings.refresh()
                _RUNTIME_SETTINGS = settings
    return _RUNTIME_SETTINGS
