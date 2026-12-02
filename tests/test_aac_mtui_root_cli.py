"""Focused unit tests for `--mtui-root` CLI support in `audit_and_compare.py` and `unattended_batch_ops.md` fallback order."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
from PIL import Image

from mtui_mcp.config import get_runtime_settings
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import save_page_json_atomic, save_rgb_image_atomic


def _load_aac_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / ".agents"
        / "skills"
        / "mtui-manga-proofreading"
        / "scripts"
        / "audit_and_compare.py"
    )
    spec = importlib.util.spec_from_file_location("audit_and_compare_mtui_root_cli", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_mtui_root(base: Path, *, format_ext: str = "webp") -> Path:
    root = base / "fake_mtui_root"
    (root / "manga_translator").mkdir(parents=True)
    (root / "manga_translator" / "__init__.py").write_text("", encoding="utf-8")
    (root / "manga_translator" / "manga_translator.py").write_text("", encoding="utf-8")
    (root / "config").mkdir()
    (root / "config" / "config.json").write_text(
        json.dumps({"cli": {"format": format_ext, "save_to_source_dir": True}, "render": {"alignment": "left"}}),
        encoding="utf-8",
    )
    return root


@pytest.fixture(autouse=True)
def _restore_runtime_settings_singleton() -> Iterator[None]:
    settings = get_runtime_settings()
    orig_root = settings.mtui_root
    orig_python = settings.mtui_python
    try:
        yield
    finally:
        settings.mtui_root = orig_root
        settings.mtui_python = orig_python


@pytest.mark.parametrize(
    ("subcmd", "extra_args"),
    [
        ("translate-raw", ["--chapter-dir", "ch"]),
        ("audit", ["--chapter-dir", "ch", "--out-dir", "out"]),
        ("raw-fonts", ["--chapter-dir", "ch", "--out-dir", "out"]),
        ("detect-fonts", ["--chapter-dir", "ch"]),
        ("script-audit", ["--chapter-dir", "ch", "--out-dir", "out"]),
        ("center-bubbles", ["--chapter-dir", "ch"]),
        ("verify-crops", ["--chapter-dir", "ch", "--out-dir", "out"]),
        ("qa-audit", ["--chapter-dir", "ch", "--out-json", "qa.json"]),
        ("qa-diff", ["--before-json", "b.json", "--after-json", "a.json"]),
        ("compare", ["--before-dir", "before", "--out-dir", "cmp"]),
    ],
)
def test_all_ten_subparsers_accept_mtui_root_before_after_and_omitted(
    subcmd: str, extra_args: list[str], tmp_path: Path
) -> None:
    aac = _load_aac_module()
    parser = aac._build_arg_parser()
    target_root = tmp_path / "custom_mtui"

    # 1. `--mtui-root <dir> <subcmd> ...` (must NOT be overwritten to None by subparser defaults)
    ns_before = parser.parse_args(["--mtui-root", str(target_root), subcmd, *extra_args])
    assert ns_before.cmd == subcmd
    assert ns_before.mtui_root == target_root

    # 2. `<subcmd> ... --mtui-root <dir>`
    ns_after = parser.parse_args([subcmd, *extra_args, "--mtui-root", str(target_root)])
    assert ns_after.cmd == subcmd
    assert ns_after.mtui_root == target_root

    # 3. Omitted -> `mtui_root is None`
    ns_none = parser.parse_args([subcmd, *extra_args])
    assert ns_none.cmd == subcmd
    assert ns_none.mtui_root is None


def test_cmd_translate_raw_refreshes_early_with_mtui_root_without_calling_discover_on_rendered_chapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aac = _load_aac_module()
    fake_root = _make_fake_mtui_root(tmp_path)

    chapter = tmp_path / "ch_ready"
    chapter.mkdir()
    src_p = chapter / "001.png"
    page_rgb = np.full((240, 200, 3), 235, dtype=np.uint8)
    Image.fromarray(page_rgb).save(src_p)

    paths = resolve_page_paths(src_p)
    ren_rgb = page_rgb.copy()
    ren_rgb[40:90, 40:90] = (20, 40, 180)
    res_p = chapter / "manga_translator_work" / "result" / "001.png"
    save_rgb_image_atomic(ren_rgb, res_p)
    save_page_json_atomic(
        paths,
        str(src_p.resolve()),
        {
            "last_output_path": str(res_p.resolve()),
            "regions": [
                {
                    "lines": [[[40.0, 40.0], [90.0, 40.0], [90.0, 90.0], [40.0, 90.0]]],
                    "text": "あ",
                    "translation": "啊",
                    "font_family": "FZHei-B01",
                    "font_size": 24,
                    "direction": "v",
                }
            ],
        },
        auto_initial_snapshot=False,
    )

    # Guard: `_discover_mtui_runtime` must NEVER be called when all pages already have JSON + rendered output!
    monkeypatch.setattr(
        aac,
        "_discover_mtui_runtime",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not call _discover_mtui_runtime on ready chapter!")),
    )

    observed_roots_during_resolve: list[Path | None] = []
    orig_resolve = aac._resolve_page_rendered_status

    def _spy_resolve(sp: Path):
        observed_roots_during_resolve.append(get_runtime_settings().mtui_root)
        return orig_resolve(sp)

    monkeypatch.setattr(aac, "_resolve_page_rendered_status", _spy_resolve)

    # Case A: explicit `mtui_root=fake_root` refreshes `get_runtime_settings()` BEFORE `_resolve_page_rendered_status`
    before_a = tmp_path / "before_a"
    aac.cmd_translate_raw(chapter, backup_before_dir=before_a, overwrite=False, mtui_root=fake_root)
    assert observed_roots_during_resolve and observed_roots_during_resolve[0] == fake_root.resolve()
    assert (before_a / "001.png").is_file()

    # Case B: `mtui_root=None` leaves existing runtime settings untouched and still does not call `_discover_mtui_runtime`
    sentinel_root = _make_fake_mtui_root(tmp_path / "sentinel")
    get_runtime_settings().mtui_root = sentinel_root.resolve()
    observed_roots_during_resolve.clear()
    before_b = tmp_path / "before_b"
    aac.cmd_translate_raw(chapter, backup_before_dir=before_b, overwrite=False, mtui_root=None)
    assert observed_roots_during_resolve and observed_roots_during_resolve[0] == sentinel_root.resolve()
    assert (before_b / "001.png").is_file()


def test_main_propagates_mtui_root_and_preserves_pure_json_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    aac = _load_aac_module()
    fake_root = _make_fake_mtui_root(tmp_path)

    chapter = tmp_path / "ch_json"
    chapter.mkdir()
    src_p = chapter / "001.png"
    raw_rgb = np.full((300, 260, 3), 245, dtype=np.uint8)
    Image.fromarray(raw_rgb).save(src_p)
    paths = resolve_page_paths(src_p)
    save_rgb_image_atomic(raw_rgb, paths.inpainted_path)
    save_rgb_image_atomic(raw_rgb, paths.rendered_output_path)
    save_page_json_atomic(
        paths,
        str(src_p.resolve()),
        {
            "last_output_path": str(paths.rendered_output_path.resolve()),
            "regions": [
                {
                    "lines": [[[50.0, 50.0], [120.0, 50.0], [120.0, 160.0], [50.0, 160.0]]],
                    "center": [85.0, 105.0],
                    "text": "テスト",
                    "translation": "测试台词",
                    "font_family": "FZHei-B01",
                    "font_size": 26,
                    "direction": "v",
                    "alignment": "left",
                }
            ],
        },
        auto_initial_snapshot=False,
    )

    monkeypatch.delenv("MTUI_ROOT", raising=False)

    # 1. `aac --mtui-root <fake_root> script-audit ...` -> pure JSON stdout, zero stderr noise, env & singleton refreshed
    sa_out = tmp_path / "sa_out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_and_compare.py", "--mtui-root", str(fake_root), "script-audit", "--chapter-dir", str(chapter), "--out-dir", str(sa_out)],
    )
    capsys.readouterr()
    aac.main()
    cap_sa = capsys.readouterr()
    assert cap_sa.err == ""
    parsed_sa = json.loads(cap_sa.out)
    assert parsed_sa["total_regions"] == 1
    assert os.environ.get("MTUI_ROOT") == str(fake_root.resolve())
    assert get_runtime_settings().mtui_root == fake_root.resolve()

    # 2. `aac verify-crops ... --mtui-root <fake_root>` -> pure JSON stdout, zero stderr noise
    vc_out = tmp_path / "vc_out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_and_compare.py", "verify-crops", "--chapter-dir", str(chapter), "--out-dir", str(vc_out), "--mtui-root", str(fake_root)],
    )
    aac.main()
    cap_vc = capsys.readouterr()
    assert cap_vc.err == ""
    parsed_vc = json.loads(cap_vc.out)
    assert parsed_vc["total_bubbles_exported"] == 1


def test_unattended_batch_ops_prioritizes_single_page_mcp_before_cli() -> None:
    batch_md = (
        Path(__file__).resolve().parents[1]
        / ".agents"
        / "skills"
        / "mtui-manga-proofreading"
        / "references"
        / "unattended_batch_ops.md"
    ).read_text(encoding="utf-8")
    idx_single_page = batch_md.index("② 把大范围调用拆成单页调用")
    idx_cli_fallback = batch_md.index("③ 改用等价的 CLI 子命令")
    assert idx_single_page < idx_cli_fallback
