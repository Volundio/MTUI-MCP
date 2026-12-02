"""Unit tests for repo-local `.env` discovery precedence and `font_catalog` caching."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import mtui_mcp.config as config_mod
import mtui_mcp.font_catalog as font_catalog_mod
from mtui_mcp.config import _discover_mtui_python, _discover_mtui_root, _read_repo_dotenv, get_runtime_settings
from mtui_mcp.font_catalog import check_missing_glyphs, clear_font_catalog_cache


def _make_fake_mtui_root(base: Path) -> tuple[Path, Path]:
    pkg = base / "manga_translator"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "manga_translator.py").write_text("", encoding="utf-8")
    py_rel = Path(".venv/Scripts/python.exe") if os.name == "nt" else Path(".venv/bin/python")
    py_exe = base / py_rel
    py_exe.parent.mkdir(parents=True, exist_ok=True)
    py_exe.write_bytes(b"")
    return base.resolve(), py_exe.resolve()


def test_read_repo_dotenv_parsing_and_missing_file(tmp_path: Path) -> None:
    assert _read_repo_dotenv(tmp_path / "does_not_exist.env") == {}

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n"
        "# Full-line comment\n"
        "MTUI_ROOT = \"D:/Example/manga-translator-ui\"\n"
        "export MTUI_PYTHON='D:/Example/.venv/Scripts/python.exe'\n"
        "UNQUOTED_KEY=plain_value # trailing comment\n"
        "INVALID_LINE_WITHOUT_EQUALS\n",
        encoding="utf-8",
    )
    parsed = _read_repo_dotenv(env_file)
    assert parsed["MTUI_ROOT"] == "D:/Example/manga-translator-ui"
    assert parsed["MTUI_PYTHON"] == "D:/Example/.venv/Scripts/python.exe"
    assert parsed["UNQUOTED_KEY"] == "plain_value"
    assert "INVALID_LINE_WITHOUT_EQUALS" not in parsed


def test_discover_mtui_root_and_python_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("MTUI_ROOT", "MANGA_TRANSLATOR_UI_ROOT", "MANGA_TRANSLATOR_ROOT", "MTUI_PYTHON"):
        monkeypatch.delenv(key, raising=False)

    root_dotenv, _ = _make_fake_mtui_root(tmp_path / "from_dotenv")
    root_osenv, _ = _make_fake_mtui_root(tmp_path / "from_osenv")
    root_explicit, _ = _make_fake_mtui_root(tmp_path / "from_explicit")

    py_dotenv = tmp_path / "py_dotenv.exe"
    py_osenv = tmp_path / "py_osenv.exe"
    py_explicit = tmp_path / "py_explicit.exe"
    for p in (py_dotenv, py_osenv, py_explicit):
        p.write_bytes(b"")

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        f'MTUI_ROOT="{root_dotenv}"\nMTUI_PYTHON="{py_dotenv}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "_REPO_DOTENV_PATH", dotenv_path)

    # 1. Repo `.env` wins over automatic fallback candidates when OS env is unset
    assert _discover_mtui_root() == root_dotenv
    assert _discover_mtui_python(root_dotenv) == py_dotenv.resolve()

    # 2. `os.environ` overrides repo `.env`
    monkeypatch.setenv("MTUI_ROOT", str(root_osenv))
    monkeypatch.setenv("MTUI_PYTHON", str(py_osenv))
    assert _discover_mtui_root() == root_osenv
    assert _discover_mtui_python(root_osenv) == py_osenv.resolve()

    # 3. `explicit` argument overrides both `os.environ` and repo `.env`
    assert _discover_mtui_root(str(root_explicit)) == root_explicit
    assert _discover_mtui_python(root_explicit, str(py_explicit)) == py_explicit.resolve()


@pytest.mark.skipif(
    not Path("D:/Github_Open/manga-translator-ui/manga_translator/manga_translator.py").is_file(),
    reason="Local D:/Github_Open/manga-translator-ui installation not present on this host",
)
def test_default_resolution_hits_github_open_and_patched_fonts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("MTUI_ROOT", "MANGA_TRANSLATOR_UI_ROOT", "MANGA_TRANSLATOR_ROOT"):
        monkeypatch.delenv(key, raising=False)

    expected = Path("D:/Github_Open/manga-translator-ui").resolve()

    # Both with real repo `.env` AND with `.env` absent (testing candidate order), resolves `D:/Github_Open/manga-translator-ui`
    assert _discover_mtui_root() == expected
    monkeypatch.setattr(config_mod, "_REPO_DOTENV_PATH", tmp_path / "absent.env")
    assert _discover_mtui_root() == expected

    settings = get_runtime_settings()
    orig_root, orig_py = settings.mtui_root, settings.mtui_python
    try:
        settings.refresh()
        assert settings.mtui_root == expected
        assert settings.fonts_dir is not None
        font_files = [
            f for f in settings.fonts_dir.iterdir() if f.is_file() and f.suffix.lower() in font_catalog_mod.FONT_EXTENSIONS
        ]
        assert len(font_files) >= 60
        clear_font_catalog_cache()
        assert check_missing_glyphs("FZHei-B01", "︙・‼⁉") == []
        assert check_missing_glyphs("FZZhunYuan-M02", "︙・‼⁉") == []
    finally:
        settings.mtui_root = orig_root
        settings.mtui_python = orig_py


def test_font_catalog_cache_capacities_hit_reuse_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert font_catalog_mod._inspect_font_names.cache_parameters()["maxsize"] == 2048
    assert font_catalog_mod._inspect_font_file.cache_parameters()["maxsize"] == 2048
    assert font_catalog_mod._find_font_codepoints.cache_parameters()["maxsize"] == 512

    fake_proj_fonts = tmp_path / "proj_fonts"
    fake_sys_fonts = tmp_path / "sys_fonts"
    fake_proj_fonts.mkdir()
    fake_sys_fonts.mkdir()

    # Copy one lightweight .ttf if available so 2-stage `_inspect_font_names` vs `_inspect_font_file` is verified
    sample_ttf = Path("D:/Github_Open/manga-translator-ui/fonts/anime_ace.ttf")
    if sample_ttf.is_file():
        (fake_proj_fonts / "anime_ace.ttf").write_bytes(sample_ttf.read_bytes())

    monkeypatch.setattr(font_catalog_mod, "_system_font_dirs", lambda: [fake_sys_fonts])
    monkeypatch.setattr(
        type(get_runtime_settings()),
        "fonts_dir",
        property(lambda _s: fake_proj_fonts),
    )

    clear_font_catalog_cache()
    assert font_catalog_mod._inspect_font_names.cache_info().currsize == 0
    assert font_catalog_mod._inspect_font_file.cache_info().currsize == 0
    assert font_catalog_mod._find_font_codepoints.cache_info().currsize == 0

    # Unfound font scans ONLY lightweight `_inspect_font_names` (0 full `cmap+loca+glyf` `_inspect_font_file` parses!)
    # and caches `None` on first miss so subsequent calls hit `_find_font_codepoints` in O(1)
    unknown_family = "__Nonexistent_Manga_Font_Cache_Test_2026__"
    assert check_missing_glyphs(unknown_family, "测试") == []
    misses_after_first = font_catalog_mod._find_font_codepoints.cache_info().misses
    hits_before_repeat = font_catalog_mod._find_font_codepoints.cache_info().hits
    if sample_ttf.is_file():
        assert font_catalog_mod._inspect_font_names.cache_info().currsize == 1
        assert font_catalog_mod._inspect_font_file.cache_info().currsize == 0

    for _ in range(5):
        assert check_missing_glyphs(f"{unknown_family}::Regular", "测试ABC") == []

    info_after = font_catalog_mod._find_font_codepoints.cache_info()
    assert info_after.misses == misses_after_first
    assert info_after.hits == hits_before_repeat + 5

    if sample_ttf.is_file():
        # Matching font lookup parses full `cmap+loca+glyf` ONLY on the matched font file
        assert check_missing_glyphs("anime_ace", "ABC") == []
        assert font_catalog_mod._inspect_font_file.cache_info().currsize == 1

    clear_font_catalog_cache()
    assert font_catalog_mod._inspect_font_names.cache_info().currsize == 0
    assert font_catalog_mod._inspect_font_file.cache_info().currsize == 0
    assert font_catalog_mod._find_font_codepoints.cache_info().currsize == 0
