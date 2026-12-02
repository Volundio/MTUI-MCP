"""Phase 1 unit tests for config readiness ranking, 2-stage/2-pass font catalog, worker locking/cache, client timeout, and server page subsets."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image

import mtui_mcp.config as config_mod
import mtui_mcp.font_catalog as font_catalog_mod
import mtui_mcp.server as server_mod
from mtui_mcp.config import _discover_mtui_root, get_runtime_settings
from mtui_mcp.font_catalog import check_missing_glyphs, clear_font_catalog_cache
from mtui_mcp.font_detector import CACHE_VERSION, load_font_detection_cache
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import save_page_json_atomic
from mtui_mcp.worker.client import MtuiWorkerClient
from mtui_mcp.worker.engine_worker import EngineRuntime


def _build_synthetic_ttfont(
    en_family: str,
    chars: str,
    *,
    extra_cjk_names: list[tuple[int, str]] | None = None,
    style_name: str = "Regular",
) -> TTFont:
    """Create a valid in-memory TrueType `TTFont` with non-empty box contours for `chars`."""
    unique_chars = sorted(set(chars) | {"?"})
    glyph_order = [".notdef", *[f"u{ord(c):04X}" for c in unique_chars]]
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({ord(c): f"u{ord(c):04X}" for c in unique_chars})

    glyphs = {}
    metrics = {}
    for gname in glyph_order:
        pen = TTGlyphPen(None)
        pen.moveTo((100, 100))
        pen.lineTo((700, 100))
        pen.lineTo((700, 700))
        pen.lineTo((100, 700))
        pen.closePath()
        glyphs[gname] = pen.glyph()
        metrics[gname] = (1000, 100)

    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=850, descent=-150)
    fb.setupNameTable(
        {
            "familyName": en_family,
            "styleName": style_name,
            "uniqueFontIdentifier": f"{en_family}-{style_name}",
            "fullName": f"{en_family} {style_name}",
            "psName": re_safe_ps(en_family, style_name),
            "version": "Version 1.0",
        }
    )
    fb.setupOS2()
    fb.setupPost()

    tt = fb.font
    if extra_cjk_names:
        nt = tt["name"]
        for lang_id, fam_str in extra_cjk_names:
            nt.setName(fam_str, 1, 3, 1, lang_id)
            nt.setName(fam_str, 16, 3, 1, lang_id)
    return tt


def re_safe_ps(fam: str, style: str) -> str:
    cleaned = "".join(ch for ch in f"{fam}-{style}" if ch.isalnum() or ch == "-")
    return cleaned or "SyntheticFont"


def _make_mtui_skeleton(root: Path, *, with_venv: bool = False, font_count: int = 0) -> Path:
    pkg = root / "manga_translator"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "manga_translator.py").write_text("", encoding="utf-8")
    if with_venv:
        py_rel = Path(".venv/Scripts/python.exe") if os.name == "nt" else Path(".venv/bin/python")
        py_p = root / py_rel
        py_p.parent.mkdir(parents=True, exist_ok=True)
        py_p.write_bytes(b"")
    if font_count > 0:
        fdir = root / "fonts"
        fdir.mkdir(parents=True, exist_ok=True)
        for idx in range(font_count):
            (fdir / f"f_{idx:02d}.ttf").write_bytes(b"")
    return root.resolve()


def test_config_heuristic_readiness_ranking_when_dotenv_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("MTUI_ROOT", "MANGA_TRANSLATOR_UI_ROOT", "MANGA_TRANSLATOR_ROOT", "MTUI_PYTHON"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_mod, "_REPO_DOTENV_PATH", tmp_path / "missing.env")

    # `cwd / "manga-translator-ui"` (earlier heuristic index) is an unconfigured 2-font skeleton worktree;
    # `cwd.parent / "manga-translator-ui"` (later heuristic index) is a complete install with `.venv` + 25 fonts!
    parent_dir = tmp_path / "workspace_parent"
    work_cwd = parent_dir / "active_repo"
    work_cwd.mkdir(parents=True)
    skeleton_early = _make_mtui_skeleton(work_cwd / "manga-translator-ui", with_venv=False, font_count=2)
    full_later = _make_mtui_skeleton(parent_dir / "manga-translator-ui", with_venv=True, font_count=25)

    monkeypatch.chdir(work_cwd)
    orig_is_valid = config_mod._is_valid_mtui_root
    monkeypatch.setattr(
        config_mod,
        "_is_valid_mtui_root",
        lambda p: p.resolve() in (skeleton_early, full_later) and orig_is_valid(p),
    )

    # Heuristic ranking picks `full_later` over `skeleton_early`
    assert _discover_mtui_root() == full_later

    # Explicit, OS env, and `.env` STILL win unconditionally even when pointing at `skeleton_early`!
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(f'MTUI_ROOT="{skeleton_early}"\n', encoding="utf-8")
    monkeypatch.setattr(config_mod, "_REPO_DOTENV_PATH", dotenv_file)
    assert _discover_mtui_root() == skeleton_early


def test_font_catalog_two_stage_cold_scan_and_thread_lock_no_stampede(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "proj_fonts"
    sys_dir = tmp_path / "sys_fonts"
    proj_dir.mkdir()
    sys_dir.mkdir()

    for idx in range(5):
        tt_u = _build_synthetic_ttfont(f"UnrelatedFont{idx}", "ABC")
        tt_u.save(proj_dir / f"unrelated_{idx}.ttf")
        tt_u.close()

    tt_target = _build_synthetic_ttfont("TargetMangaFont", "测试甲乙")
    tt_target.save(sys_dir / "z_target_manga.ttf")
    tt_target.close()

    monkeypatch.setattr(font_catalog_mod, "_system_font_dirs", lambda: [sys_dir])
    monkeypatch.setattr(type(get_runtime_settings()), "fonts_dir", property(lambda _s: proj_dir))
    clear_font_catalog_cache()

    barrier = threading.Barrier(8)

    def _worker_lookup(_i: int) -> list[str]:
        barrier.wait(timeout=5.0)
        return check_missing_glyphs("TargetMangaFont", "测试甲丙")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker_lookup, range(8)))

    assert results == [["丙"]] * 8
    # `_FONT_LOOKUP_LOCK` ensures all 8 concurrent threads share 1 `_find_font_codepoints` miss (zero stampede)
    assert font_catalog_mod._find_font_codepoints.cache_info().misses == 1
    assert font_catalog_mod._find_font_codepoints.cache_info().hits == 7
    # Full `cmap+loca+glyf` `_inspect_font_file` ran ONLY on the 1 matched target font, NOT the 5 unrelated fonts!
    assert font_catalog_mod._inspect_font_names.cache_info().currsize == 6
    assert font_catalog_mod._inspect_font_file.cache_info().currsize == 1


@pytest.mark.skipif(
    not Path("D:/Github_Open/manga-translator-ui/fonts/SIMLI.TTF").is_file(),
    reason="Local D:/Github_Open/manga-translator-ui/fonts/SIMLI.TTF not present on this host",
)
def test_live_lisu_cold_start_under_half_second() -> None:
    settings = get_runtime_settings()
    orig_root, orig_py = settings.mtui_root, settings.mtui_python
    try:
        settings.refresh(mtui_root="D:/Github_Open/manga-translator-ui")
        clear_font_catalog_cache()
        t0 = time.perf_counter()
        missing = check_missing_glyphs("LiSu", "测试隶书")
        elapsed = time.perf_counter() - t0
        assert missing == []
        assert elapsed < 0.5, f"Cold-start LiSu lookup took {elapsed:.3f}s (expected < 0.5s)"
    finally:
        settings.mtui_root = orig_root
        settings.mtui_python = orig_py
        clear_font_catalog_cache()


def test_font_catalog_two_pass_exact_multilang_subface_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "proj_fonts"
    sys_dir = tmp_path / "sys_fonts"
    proj_dir.mkdir()
    sys_dir.mkdir()

    # 1. Exact Pass 1a beats substring: `project/Arial-Unicode-Regular.ttf` ("Arial Unicode MS", has '中')
    #    must NOT hijack `"Arial"` away from `system/arial.ttf` ("Arial", lacks '中')!
    tt_arial_uni = _build_synthetic_ttfont("Arial Unicode MS", "ABC中")
    tt_arial_uni.save(proj_dir / "Arial-Unicode-Regular.ttf")
    tt_arial_uni.close()

    tt_arial = _build_synthetic_ttfont("Arial", "ABC")
    tt_arial.save(sys_dir / "arial.ttf")
    tt_arial.close()

    # 2. Multi-lang `nameID(1, 16)`: Traditional `0x0404` + Simplified `0x0804` + Japanese `0x0411` all indexed!
    tt_wk = _build_synthetic_ttfont(
        "LXGW WenKai",
        "文楷字",
        extra_cjk_names=[(0x0404, "霞鶩文楷"), (0x0804, "霞鹜文楷"), (0x0411, "シャオライテスト")],
    )
    tt_wk.save(proj_dir / "LXGWWenKai-Regular.ttf")
    tt_wk.close()

    # 3. `.ttc` per-subface codepoints: Face 0 (`SubFaceAlpha`) has '甲' only; Face 1 (`SubFaceBeta`) has '乙' only
    tt_sub_a = _build_synthetic_ttfont("SubFaceAlpha", "甲")
    tt_sub_b = _build_synthetic_ttfont("SubFaceBeta", "乙")
    ttc = TTCollection()
    ttc.fonts = [tt_sub_a, tt_sub_b]
    ttc.save(proj_dir / "dual_subface.ttc")
    tt_sub_a.close()
    tt_sub_b.close()

    # 4. Pass 1a (`nameID`) beats Pass 1b (`fp.stem`): `sys/gothic.ttf` (`qt_family="Century Gothic"`) vs `sys/real_gothic.ttf` (`qt_family="Gothic"`)
    tt_cent = _build_synthetic_ttfont("Century Gothic", "A")
    tt_cent.save(sys_dir / "gothic.ttf")
    tt_cent.close()
    tt_real_g = _build_synthetic_ttfont("Gothic", "A日")
    tt_real_g.save(sys_dir / "z_real_gothic.ttf")
    tt_real_g.close()

    # 5. Pass 2 (`len >= 5` prefix/substring fallback): `"HuiwenMincho-Plus"` matches `"HuiwenMincho-Plus-v2.1"`, while short `"hei"` does not hijack
    tt_hw = _build_synthetic_ttfont("HuiwenMincho-Plus-v2.1", "汇文明朝")
    tt_hw.save(proj_dir / "HuiwenMincho-Plus-v2.1.ttf")
    tt_hw.close()

    monkeypatch.setattr(font_catalog_mod, "_system_font_dirs", lambda: [sys_dir])
    monkeypatch.setattr(type(get_runtime_settings()), "fonts_dir", property(lambda _s: proj_dir))
    clear_font_catalog_cache()

    assert check_missing_glyphs("Arial", "A中") == ["中"]
    assert check_missing_glyphs("Arial Unicode MS", "A中") == []
    assert check_missing_glyphs("霞鹜文楷", "文楷缺") == ["缺"]
    assert check_missing_glyphs("霞鶩文楷", "文楷缺") == ["缺"]
    assert check_missing_glyphs("シャオライテスト", "文楷缺") == ["缺"]
    assert check_missing_glyphs("SubFaceAlpha", "甲乙") == ["乙"]
    assert check_missing_glyphs("SubFaceBeta", "甲乙") == ["甲"]
    assert check_missing_glyphs("Gothic", "A日") == []
    assert check_missing_glyphs("HuiwenMincho-Plus", "汇文明朝缺") == ["缺"]
    assert check_missing_glyphs("hei", "不存在短词劫持") == []


class _SpyRLock:
    def __init__(self) -> None:
        self._rlock = threading.RLock()
        self.depth = 0
        self.enter_depths: list[int] = []

    def __enter__(self) -> "_SpyRLock":
        self._rlock.__enter__()
        self.depth += 1
        self.enter_depths.append(self.depth)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.depth -= 1
        self._rlock.__exit__(exc_type, exc, tb)


def test_engine_worker_lock_serialization_and_zero_region_cache_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mtui = _make_mtui_skeleton(tmp_path / "mtui_root", with_venv=False)
    mdir = fake_mtui / "models" / "yuzumarker"
    mdir.mkdir(parents=True)
    (mdir / "font-labels-ex.json").write_text("[]", encoding="utf-8")
    ckpt_file = mdir / "4x-epoch=18.ckpt"
    with open(ckpt_file, "wb") as f:
        f.seek(305_000_000)
        f.write(b"\x00")

    chapter = tmp_path / "ch_empty_pages"
    chapter.mkdir()
    p1 = chapter / "001.png"
    p2 = chapter / "002.png"
    blank = np.full((240, 180, 3), 255, dtype=np.uint8)
    Image.fromarray(blank).save(p1)
    Image.fromarray(blank).save(p2)

    # Page 1: 0 regions; Page 2: only a <4px degenerate region (2x2px)
    paths1 = resolve_page_paths(p1)
    paths2 = resolve_page_paths(p2)
    save_page_json_atomic(paths1, str(p1.resolve()), {"regions": []}, auto_initial_snapshot=False)
    save_page_json_atomic(
        paths2,
        str(p2.resolve()),
        {
            "regions": [
                {
                    "lines": [[[10.0, 10.0], [12.0, 10.0], [12.0, 12.0], [10.0, 12.0]]],
                    "text": "",
                    "translation": "",
                }
            ]
        },
        auto_initial_snapshot=False,
    )

    runtime = EngineRuntime(str(fake_mtui))
    spy_lock = _SpyRLock()
    runtime.lock = spy_lock  # type: ignore[assignment]

    # Inject lightweight `torch` / `torchvision` stubs (since `mtui-mcp`'s own venv omits CUDA wheels)
    # and guard `torch.load` so any attempt to load ResNet ckpts on 0/<4px pages fails immediately!
    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.ModuleType("torch.nn")  # type: ignore[attr-defined]
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.load = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[attr-defined]
        AssertionError("Must not load ResNet ckpts for 0/<4px pages!")
    )
    fake_tv = types.ModuleType("torchvision")
    fake_tv_models = types.ModuleType("torchvision.models")
    fake_tv_models.resnet50 = lambda **_kw: None  # type: ignore[attr-defined]
    fake_tv.models = fake_tv_models  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torchvision", fake_tv)
    monkeypatch.setitem(sys.modules, "torchvision.models", fake_tv_models)

    res = runtime.detect_fonts({"target_path": str(chapter)})
    assert res["status"] == "ok"
    assert res["scanned_pages"] == 0
    assert spy_lock.enter_depths and spy_lock.depth == 0

    # Verify `.yuzumarker_font_cache.json` persisted BOTH `001` and `002` so `run_qa_audit` never loops!
    cached = load_font_detection_cache(paths1.work_dir)
    assert cached.get("version") == CACHE_VERSION
    assert cached["pages"]["001"] == {"by_bbox_sig": {}, "by_ridx": {}}
    assert cached["pages"]["002"] == {"by_bbox_sig": {}, "by_ridx": {}}

    # Also verify `run_cli_pipeline` holds `self.lock` across nested `self.release_vram()`
    spy_lock.enter_depths.clear()
    observed_depth_in_subproc: list[int] = []

    def _fake_subproc_run(*_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        observed_depth_in_subproc.append(spy_lock.depth)
        return subprocess.CompletedProcess(args=["python"], returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_subproc_run)
    cli_res = runtime.run_cli_pipeline({"inputs": [str(p1)]})
    assert cli_res["status"] == "ok"
    assert observed_depth_in_subproc == [1]
    assert max(spy_lock.enter_depths) >= 2  # outer `run_cli_pipeline` + re-entrant `release_vram`
    assert spy_lock.depth == 0


def test_worker_client_catches_bare_timeout_error_and_shuts_down(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    client = MtuiWorkerClient()
    client._stderr_ring.append("simulated hung worker traceback")
    shutdown_calls: list[bool] = []

    monkeypatch.setattr(client, "ensure_started", lambda *_a, **_kw: 54321)
    monkeypatch.setattr(client, "shutdown", lambda: shutdown_calls.append(True))
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("socket read timed out")),
    )

    with pytest.raises(RuntimeError, match="MTUI Worker connection lost during render_page"):
        client.call("render_page", {"source_path": "p1.png"}, timeout_sec=1.0)
    assert len(shutdown_calls) == 1


def test_server_page_and_region_subset_kwargs_and_scoped_qa_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chapter = tmp_path / "ch_subset"
    chapter.mkdir()
    blank = np.full((200, 160, 3), 250, dtype=np.uint8)
    for stem in ("001", "002", "003", "004"):
        img_p = chapter / f"{stem}.png"
        Image.fromarray(blank).save(img_p)
        pp = resolve_page_paths(img_p)
        save_page_json_atomic(
            pp,
            str(img_p.resolve()),
            {
                "regions": [
                    {
                        "lines": [[[20.0, 20.0], [80.0, 20.0], [80.0, 100.0], [20.0, 100.0]]],
                        "text": "テスト",
                        "translation": "测试",
                        "direction": "v",
                    }
                ]
            },
            auto_initial_snapshot=False,
        )

    # 1. `mtui_render_pages` subsets by 1-based page number + stem AND forwards subset to `run_closed_loop_bubble_centering`
    rendered_names: list[str] = []
    center_kwargs_seen: list[dict[str, Any]] = []

    monkeypatch.setattr(
        server_mod,
        "_render_single_page_via_worker",
        lambda paths, **_kw: rendered_names.append(paths.source_path.name) or {"output_path": str(paths.rendered_output_path)},
    )
    monkeypatch.setattr(
        server_mod,
        "run_closed_loop_bubble_centering",
        lambda _tp, **kw: center_kwargs_seen.append(kw) or {"002.png": []},
    )

    out_ren = json.loads(
        server_mod.mtui_render_pages(str(chapter), center_bubbles=True, pages=[2, "004"])
    )
    assert out_ren["rendered_count"] == 2
    assert rendered_names == ["002.png", "004.png"]
    assert center_kwargs_seen[0]["pages"] == [2, "004"]
    assert "page_start" not in center_kwargs_seen[0]

    # 2. `mtui_center_bubbles` omits subset kwargs when `None`, and forwards `pages`/`page_start`/`page_end`/`region_indices` when set
    center_kwargs_seen.clear()
    server_mod.mtui_center_bubbles(str(chapter), passes=1)
    assert set(center_kwargs_seen[0].keys()) == {"passes", "render_page_fn"}

    center_kwargs_seen.clear()
    server_mod.mtui_center_bubbles(str(chapter), passes=2, page_start=2, page_end=3, region_indices=[0, 2])
    assert center_kwargs_seen[0]["page_start"] == 2
    assert center_kwargs_seen[0]["page_end"] == 3
    assert center_kwargs_seen[0]["region_indices"] == [0, 2]

    # 3. `mtui_qa_audit` with `diff_against_json` AND `pages=[2]` scopes `diff_qa_audits` strictly to `002.png`
    before_json = tmp_path / "qa_before.json"
    before_json.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "page_name": "001.png",
                        "issues": [{"severity": "error", "category": "empty_translation", "region_index": 0}],
                    },
                    {"page_name": "002.png", "issues": []},
                ]
            }
        ),
        encoding="utf-8",
    )
    qa_kwargs_seen: list[dict[str, Any]] = []

    def _fake_run_qa_audit(_tp: str, **kw: Any) -> dict[str, Any]:
        qa_kwargs_seen.append(kw)
        return {
            "audited_pages": 1,
            "error_count": 1,
            "pages": [
                {
                    "page_name": "002.png",
                    "issues": [{"severity": "error", "category": "vertical_alignment_mismatch", "region_index": 0}],
                }
            ],
        }

    monkeypatch.setattr(server_mod, "run_qa_audit", _fake_run_qa_audit)
    out_qa = json.loads(
        server_mod.mtui_qa_audit(str(chapter), pages=[2], diff_against_json=str(before_json), summary_only=True)
    )
    assert qa_kwargs_seen[0]["pages"] == [2]
    assert "page_start" not in qa_kwargs_seen[0]
    diff = out_qa["regression_diff"]
    # `001.png` was NOT audited in this subset, so its baseline error MUST NOT be miscounted as resolved!
    assert diff["before_error_count"] == 0
    assert diff["resolved_error_count"] == 0
    assert diff["newly_introduced_error_count"] == 1
    assert diff["passed"] is False
