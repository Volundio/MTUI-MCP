"""Phase 1 unit tests for `qa_auditor.py`, `font_detector.py`, and Skill docs (`1.3`–`1.6`, `1.8`, `2.8-a`, `2.10`)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import mtui_mcp.qa_auditor as qa_mod
from mtui_mcp.font_detector import CACHE_VERSION, recommend_mtui_font_for_prediction
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import encode_mask_base64, save_page_json_atomic, save_rgb_image_atomic
from mtui_mcp.qa_auditor import _estimate_raw_main_char_size, audit_single_page, run_qa_audit


def _build_six_page_chapter(root: Path) -> Path:
    chapter = root / "ch_phase1"
    chapter.mkdir(parents=True)
    for idx in range(1, 7):
        stem = f"V25_{idx:03d}"
        img_p = chapter / f"{stem}.png"
        canvas = np.full((600, 480, 3), 255, dtype=np.uint8)
        # Draw enclosed speech bubble on every page
        cv2.ellipse(canvas, (240, 310), (95, 145), 0, 0, 360, (12, 12, 12), 3)
        Image.fromarray(canvas).save(img_p)

        paths = resolve_page_paths(img_p)
        save_rgb_image_atomic(canvas, paths.inpainted_path)
        save_rgb_image_atomic(canvas, paths.rendered_output_path)

        regs = [
            {
                "lines": [[[195.0, 210.0], [285.0, 210.0], [285.0, 410.0], [195.0, 410.0]]],
                "text": f"台詞テスト{idx}",
                "translation": f"测试台词[BR]第{idx}页",
                "font_family": "FZHei-B01",
                "font_size": 28,
                "direction": "v",
                "alignment": "center" if idx in (2, 5) else "left",
            }
        ]
        # Add repeated cross-page top-margin series header without digits on pages 1 and 4
        if idx in (1, 4):
            regs.append(
                {
                    "lines": [[[40.0, 18.0], [210.0, 18.0], [210.0, 44.0], [40.0, 44.0]]],
                    "text": "ソード・オラトリア",
                    "translation": "剑姬神圣谭",
                    "font_family": "FZHei-B01",
                    "font_size": 18,
                    "direction": "h",
                    "alignment": "left",
                }
            )
        save_page_json_atomic(paths, str(img_p.resolve()), {"regions": regs}, auto_initial_snapshot=False)

    work_dir = chapter / "manga_translator_work"
    (work_dir / ".yuzumarker_font_cache.json").write_text(
        json.dumps({"version": CACHE_VERSION, "pages": {f"V25_{i:03d}": {"by_ridx": {}} for i in range(1, 7)}}),
        encoding="utf-8",
    )
    return chapter


def test_threadpool_deterministic_parity_and_single_cache_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`len(pages) >= 4` `ThreadPoolExecutor` path must produce deterministic page/issue output identical to sequential
    execution, detect cross-page margin headers without re-reading JSONs, and load `.yuzumarker_font_cache.json` once."""
    chapter = _build_six_page_chapter(tmp_path)

    cache_loads = 0
    real_load_cache = qa_mod.load_font_detection_cache

    def counted_load_cache(work_dir: Path):
        nonlocal cache_loads
        cache_loads += 1
        return real_load_cache(work_dir)

    json_loads = 0
    real_load_json = qa_mod.load_page_json

    def counted_load_json(paths):
        nonlocal json_loads
        json_loads += 1
        return real_load_json(paths)

    monkeypatch.setattr(qa_mod, "load_font_detection_cache", counted_load_cache)
    monkeypatch.setattr(qa_mod, "load_page_json", counted_load_json)

    rep_parallel = run_qa_audit(chapter, check_inpaint_cv=True, check_font_glyphs=False)
    assert rep_parallel["audited_pages"] == 6
    assert [p["page_name"] for p in rep_parallel["pages"]] == [f"V25_{i:03d}.png" for i in range(1, 7)]
    assert cache_loads == 1, "`.yuzumarker_font_cache.json` must be loaded once per work_dir, not per page!"
    assert json_loads == 6, "Cross-page margin header pass must reuse loaded regions without re-reading page JSONs!"

    # Verify cross-page running header on pages 1 & 4 and alignment mismatch on pages 2 & 5
    hdr_pages = [
        p["page_name"]
        for p in rep_parallel["pages"]
        if any(i["category"] == "running_header_book_title" for i in p["issues"])
    ]
    assert hdr_pages == ["V25_001.png", "V25_004.png"]
    align_pages = [
        p["page_name"]
        for p in rep_parallel["pages"]
        if any(i["category"] == "vertical_alignment_mismatch" for i in p["issues"])
    ]
    assert align_pages == ["V25_002.png", "V25_005.png"]

    # Force 1-worker execution and confirm 100% deterministic equality
    monkeypatch.setattr(qa_mod.os, "cpu_count", lambda: 1)
    rep_single_worker = run_qa_audit(chapter, check_inpaint_cv=True, check_font_glyphs=False)
    assert rep_parallel == rep_single_worker


def test_page_subset_filtering_and_yuzumarker_scan_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `pages` / `page_start` / `page_end` filtering and `report['yuzumarker_scan']` metadata contract."""
    chapter = _build_six_page_chapter(tmp_path)

    # 1. `page_start` / `page_end` (1-based inclusive)
    r_range = run_qa_audit(chapter, check_inpaint_cv=False, check_font_glyphs=False, page_start=2, page_end=4)
    assert r_range["audited_pages"] == 3
    assert [p["page_name"] for p in r_range["pages"]] == ["V25_002.png", "V25_003.png", "V25_004.png"]
    assert r_range["yuzumarker_scan"]["force_requested"] is False
    assert r_range["yuzumarker_scan"]["attempted"] is False
    assert r_range["yuzumarker_scan"]["succeeded"] is True

    # 2. `pages` mixed 1-based ints, numeric strings, stem, and filename
    r_mixed = run_qa_audit(
        chapter,
        check_inpaint_cv=False,
        check_font_glyphs=False,
        pages=[1, "3", "V25_005", "V25_006.png"],
    )
    assert [p["page_name"] for p in r_mixed["pages"]] == [
        "V25_001.png",
        "V25_003.png",
        "V25_005.png",
        "V25_006.png",
    ]

    # 3. `force_yuzumarker=True` when models are unavailable -> `succeeded=False` + clear error
    monkeypatch.setattr(qa_mod, "yuzumarker_models_available", lambda: False)
    r_no_models = run_qa_audit(chapter, check_inpaint_cv=False, check_font_glyphs=False, force_yuzumarker=True, pages=[1])
    ym_nm = r_no_models["yuzumarker_scan"]
    assert ym_nm == {
        "force_requested": True,
        "attempted": False,
        "succeeded": False,
        "models_available": False,
        "error": ym_nm["error"],
    }
    assert ym_nm["error"] and "YuzuMarker models" in ym_nm["error"]

    # 4. `force_yuzumarker=True` when worker raises -> `attempted=True`, `succeeded=False`
    monkeypatch.setattr(qa_mod, "yuzumarker_models_available", lambda: True)
    import mtui_mcp.worker.client as wc_mod

    class _BoomWorker:
        def detect_fonts(self, target_path, force_refresh=False):
            raise RuntimeError("CUDA OOM simulated")

    monkeypatch.setattr(wc_mod, "get_worker_client", lambda: _BoomWorker())
    r_err = run_qa_audit(chapter, check_inpaint_cv=True, check_font_glyphs=False, force_yuzumarker=True, pages=[2])
    assert r_err["yuzumarker_scan"] == {
        "force_requested": True,
        "attempted": True,
        "succeeded": False,
        "models_available": True,
        "error": "CUDA OOM simulated",
    }

    # 5. `force_yuzumarker=True` when worker succeeds on single-page subset -> `succeeded=True`, narrowed target
    recorded_targets: list[tuple[str, bool]] = []

    class _OkWorker:
        def detect_fonts(self, target_path, force_refresh=False):
            recorded_targets.append((Path(target_path).name, bool(force_refresh)))
            return {"status": "ok", "scanned_pages": 1}

    monkeypatch.setattr(wc_mod, "get_worker_client", lambda: _OkWorker())
    r_ok = run_qa_audit(chapter, check_inpaint_cv=True, check_font_glyphs=False, force_yuzumarker=True, pages=[2])
    assert r_ok["yuzumarker_scan"] == {
        "force_requested": True,
        "attempted": True,
        "succeeded": True,
        "models_available": True,
        "error": None,
    }
    assert recorded_targets == [("V25_002.png", True)]


def test_multiline_horizontal_raw_font_size_mismatch_fix(tmp_path: Path) -> None:
    """`2.8-a`: Multi-line `direction='h'` boxes must measure `axis=1` row height (stripping full-height outer brackets)
    instead of falling into `axis=0` column width, while still catching genuinely undersized horizontal shouts."""
    folder = tmp_path / "horiz_ch"
    folder.mkdir()
    img_p = folder / "001.png"

    page = np.full((620, 520, 3), 255, dtype=np.uint8)
    # Box #0: 2-line horizontal skill plaque [50..450, 60..190] with 24px rows + full-height outer `【…】` brackets
    cv2.rectangle(page, (50, 60), (450, 190), (10, 10, 10), 3)
    for x0 in range(95, 365, 28):
        cv2.rectangle(page, (x0, 92), (x0 + 20, 116), (15, 15, 15), 3)
    for x0 in range(95, 335, 28):
        cv2.rectangle(page, (x0, 126), (x0 + 20, 150), (15, 15, 15), 3)
    cv2.line(page, (82, 88), (82, 154), (15, 15, 15), 3)   # Left full-height bracket stem bridging inter-row gap
    cv2.line(page, (396, 88), (396, 154), (15, 15, 15), 3)  # Right full-height bracket stem

    # Box #1: Giant horizontal shout bubble [60..460, 260..540] (`400x280`) with 1-row 60px raw glyphs shrunk to 2-line fs=20!
    cv2.ellipse(page, (260, 400), (195, 135), 0, 0, 360, (10, 10, 10), 3)
    for x0 in (135, 200, 265, 330):
        cv2.rectangle(page, (x0, 370), (x0 + 46, 430), (12, 12, 12), 7)

    Image.fromarray(page).save(img_p)
    paths = resolve_page_paths(img_p)
    mask = np.zeros((620, 520), dtype=np.uint8)
    mask[84:160, 76:404] = 255
    mask[362:438, 128:385] = 255
    inp = page.copy()
    inp[mask > 0] = 255
    save_rgb_image_atomic(inp, paths.inpainted_path)
    save_rgb_image_atomic(inp, paths.rendered_output_path)

    regs = [
        {
            "lines": [[[78.0, 86.0], [402.0, 86.0], [402.0, 156.0], [78.0, 156.0]]],
            "text": "【スキル発動】火炎連撃！",
            "translation": "【技能发动】[BR]火焰连击！",
            "font_family": "FZHei-B01",
            "font_size": 24,
            "direction": "h",
            "alignment": "center",
        },
        {
            "lines": [[[130.0, 366.0], [382.0, 366.0], [382.0, 434.0], [130.0, 434.0]]],
            "text": "待てコラ！",
            "translation": "给我[BR]站住！",
            "font_family": "Source Han Sans SC::Bold",
            "font_size": 20,
            "direction": "h",
            "alignment": "center",
        },
    ]
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(mask), "regions": regs},
        auto_initial_snapshot=False,
    )

    base_g = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    inp_g = cv2.cvtColor(inp, cv2.COLOR_RGB2GRAY)
    _, saved_data = qa_mod.load_page_json(resolve_page_paths(img_p))
    cw_box0 = _estimate_raw_main_char_size(base_g, inp_g, saved_data["regions"][0])
    assert 20.0 <= cw_box0 <= 34.0, f"Expected per-row height ~24-30px, got {cw_box0}"

    rep = audit_single_page(resolve_page_paths(img_p), check_inpaint_cv=True, check_font_glyphs=False)
    size_issues = {i["region_index"]: i for i in rep["issues"] if i["category"] == "raw_font_size_mismatch"}
    assert 0 not in size_issues, "Properly sized 2-line horizontal plaque must NOT trigger raw_font_size_mismatch!"
    assert 1 in size_issues and size_issues[1]["severity"] == "error"
    assert 45 <= size_issues[1]["recommended_font_size"] <= 85


def test_font_size_ge_64_bold_routing_and_thin_dash_warnings(tmp_path: Path) -> None:
    """`2.10`: Verify `>=64px` routing `('FZHei-B01', True) -> ('Source Han Sans SC::Bold', False)`,
    `[warning] qt_synthetic_bold_dropped_large_size`, and `[warning] thin_dash_stroke_dropout_risk`."""
    pred_kakumin = {
        "pred_family": "KAKU_GOTHIC",
        "pred_conf": 0.96,
        "bold_prob": 0.95,
        "heavy_prob": 0.0,
        "family_probs": {"KAKU_GOTHIC": 0.96},
        "top_fonts": [{"font": "A-OTF-KakuminPro-Bold.otf", "family": "KAKU_GOTHIC", "prob": 0.88}],
    }
    pred_kakumin_split = {
        "pred_family": "MINCHO",
        "pred_conf": 0.502,
        "bold_prob": 0.98,
        "heavy_prob": 0.0,
        "family_probs": {"MINCHO": 0.502, "KAKU_GOTHIC": 0.498},
        "top_fonts": [{"font": "A-OTF-KakuminPro-Bold.otf", "family": "KAKU_GOTHIC", "prob": 0.49}],
    }
    pred_heavy_antique = {
        "pred_family": "ANTIQUE",
        "pred_conf": 0.95,
        "bold_prob": 0.98,
        "heavy_prob": 0.65,
        "family_probs": {"ANTIQUE": 0.95},
        "top_fonts": [{"font": "FOT-AnticCezannePro-EB.otf", "family": "ANTIQUE", "prob": 0.90}],
    }

    for pred in (pred_kakumin, pred_kakumin_split, pred_heavy_antique):
        assert recommend_mtui_font_for_prediction(pred, font_size=None)[:2] == ("FZHei-B01", True)
        assert recommend_mtui_font_for_prediction(pred, font_size=63)[:2] == ("FZHei-B01", True)
        assert recommend_mtui_font_for_prediction(pred, font_size=64)[:2] == ("Source Han Sans SC::Bold", False)
        assert recommend_mtui_font_for_prediction(pred, font_size=76)[:2] == ("Source Han Sans SC::Bold", False)

    folder = tmp_path / "bold64_ch"
    folder.mkdir()
    img_p = folder / "001.png"
    page = np.full((600, 600, 3), 255, dtype=np.uint8)
    Image.fromarray(page).save(img_p)
    paths = resolve_page_paths(img_p)
    save_rgb_image_atomic(page, paths.inpainted_path)

    regs = [
        # #0: Single-weight FZHei-B01 + bold=True at fs=68 -> warning `qt_synthetic_bold_dropped_large_size`
        {
            "lines": [[[30.0, 40.0], [120.0, 40.0], [120.0, 260.0], [30.0, 260.0]]],
            "text": "黙れ！",
            "translation": "闭嘴！",
            "font_family": "FZHei-B01",
            "bold": True,
            "font_size": 68,
            "direction": "v",
            "alignment": "left",
        },
        # #1: FZHei-B01 + bold=True at fs=60 (<64) -> NO large-size dropout warning
        {
            "lines": [[[140.0, 40.0], [220.0, 40.0], [220.0, 240.0], [140.0, 240.0]]],
            "text": "待て！",
            "translation": "站住！",
            "font_family": "FZHei-B01",
            "bold": True,
            "font_size": 60,
            "direction": "v",
            "alignment": "left",
        },
        # #2: Native `Source Han Sans SC::Bold` (bold=False) at fs=68 on KakuminPro-Bold -> 0 warnings/errors
        {
            "lines": [[[240.0, 40.0], [330.0, 40.0], [330.0, 260.0], [240.0, 260.0]]],
            "text": "行くぞ！",
            "translation": "上吧！",
            "font_family": "Source Han Sans SC::Bold",
            "bold": False,
            "font_size": 68,
            "direction": "v",
            "alignment": "left",
        },
        # #3: Unbolded `FZHei-B01` at fs=68 on KakuminPro-Bold -> `yuzumarker_bold_mismatch` recommending `Source Han Sans SC::Bold` (`bold=False`)
        {
            "lines": [[[350.0, 40.0], [440.0, 40.0], [440.0, 260.0], [350.0, 260.0]]],
            "text": "逃がさん！",
            "translation": "休想逃！",
            "font_family": "FZHei-B01",
            "bold": False,
            "font_size": 68,
            "direction": "v",
            "alignment": "left",
        },
        # #4: Frameless `stroke_width=0.24` at small `fs=24` with `││` -> warning `thin_dash_stroke_dropout_risk`
        {
            "lines": [[[460.0, 40.0], [520.0, 40.0], [520.0, 220.0], [460.0, 220.0]]],
            "text": "あ――",
            "translation": "啊││",
            "font_family": "FZHei-B01",
            "font_size": 24,
            "stroke_width": 0.24,
            "direction": "v",
            "alignment": "left",
        },
        # #5: Normal speech bubble `stroke_width=0.15` at `fs=30` with `││` -> NO thin-dash warning
        {
            "lines": [[[460.0, 260.0], [520.0, 260.0], [520.0, 440.0], [460.0, 440.0]]],
            "text": "そう――",
            "translation": "是吗││",
            "font_family": "FZHei-B01",
            "font_size": 30,
            "stroke_width": 0.15,
            "direction": "v",
            "alignment": "left",
        },
    ]
    save_page_json_atomic(paths, str(img_p.resolve()), {"regions": regs}, auto_initial_snapshot=False)
    ym_cache = {"by_ridx": {"2": pred_kakumin, "3": pred_kakumin}}

    rep_cv = audit_single_page(
        resolve_page_paths(img_p),
        check_inpaint_cv=True,
        check_font_glyphs=False,
        yuzumarker_page_cache=ym_cache,
    )
    dropped = [i for i in rep_cv["issues"] if i["category"] == "qt_synthetic_bold_dropped_large_size"]
    assert len(dropped) == 1 and dropped[0]["region_index"] == 0 and dropped[0]["severity"] == "warning"

    dash_w = [i for i in rep_cv["issues"] if i["category"] == "thin_dash_stroke_dropout_risk"]
    assert len(dash_w) == 1 and dash_w[0]["region_index"] == 4 and dash_w[0]["severity"] == "warning"

    assert not any(
        i.get("region_index") == 2 and i["category"] in ("yuzumarker_font_mismatch", "yuzumarker_bold_mismatch")
        for i in rep_cv["issues"]
    )
    bm_3 = [i for i in rep_cv["issues"] if i.get("region_index") == 3 and i["category"] == "yuzumarker_bold_mismatch"]
    assert len(bm_3) == 1
    assert bm_3[0]["recommended_font_family"] == "Source Han Sans SC::Bold"
    assert bm_3[0]["recommended_bold"] is False

    # Also verify non-CV mode (`check_inpaint_cv=False`) emits both pure-JSON warnings cleanly once
    rep_nocv = audit_single_page(resolve_page_paths(img_p), check_inpaint_cv=False, check_font_glyphs=False)
    assert [i["region_index"] for i in rep_nocv["issues"] if i["category"] == "qt_synthetic_bold_dropped_large_size"] == [0]
    assert [i["region_index"] for i in rep_nocv["issues"] if i["category"] == "thin_dash_stroke_dropout_risk"] == [4]


def test_skill_batch_render_powershell_and_pitfall_docs_contract() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    skill_dir = repo_root / ".agents" / "skills" / "mtui-manga-proofreading"
    skill_md = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    batch_md = (skill_dir / "references" / "unattended_batch_ops.md").read_text(encoding="utf-8")
    style_md = (skill_dir / "references" / "style_and_pitfalls.md").read_text(encoding="utf-8")

    assert "re_render=False" in skill_md
    assert "python -c" in skill_md
    assert "re_render=False" in batch_md
    assert "python -c" in batch_md
    assert "64px" in style_md and "qt_synthetic_bold_dropped_large_size" in style_md
    assert "thin_dash_stroke_dropout_risk" in style_md
    assert "U+8F93" in style_md
