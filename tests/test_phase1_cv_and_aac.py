"""Phase 1 unit tests for `bubble_centering.py`, `local_inpaint.py` (2.4), and `audit_and_compare.py` deduplication/CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from mtui_mcp.bubble_centering import (
    _estimate_empty_lobe_center,
    build_region_hard_safe_mask,
    center_bubbles_in_target,
    center_bubbles_on_page,
    compute_chapter_optical_centers,
    run_closed_loop_bubble_centering,
)
from mtui_mcp.local_inpaint import extract_tight_halo_glyph_mask
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import load_page_json, save_page_json_atomic, save_rgb_image_atomic


def _load_aac_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / ".agents"
        / "skills"
        / "mtui-manga-proofreading"
        / "scripts"
        / "audit_and_compare.py"
    )
    spec = importlib.util.spec_from_file_location("audit_and_compare_phase1_cv", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_page_with_bubbles(
    chapter: Path,
    name: str,
    inp_rgb: np.ndarray,
    regions: list[dict[str, Any]],
    res_rgb: np.ndarray | None = None,
) -> Path:
    chapter.mkdir(parents=True, exist_ok=True)
    img_path = chapter / name
    Image.fromarray(inp_rgb).save(img_path)
    paths = resolve_page_paths(img_path)
    save_rgb_image_atomic(inp_rgb, paths.inpainted_path)
    if res_rgb is not None:
        assert paths.rendered_output_path is not None
        save_rgb_image_atomic(res_rgb, paths.rendered_output_path)
    save_page_json_atomic(
        paths,
        str(img_path.resolve()),
        {"regions": regions},
        auto_initial_snapshot=False,
    )
    return img_path


def test_estimate_empty_lobe_center_respects_hard_safe_mask() -> None:
    lobe = np.zeros((320, 280), dtype=np.uint8)
    cv2.ellipse(lobe, (140, 160), (95, 120), 0, 0, 360, 1, -1)

    # Sibling occupies the right half (`x >= 145`) of the shared mask; `hard_safe` blocks `x >= 130`
    other_ink = np.zeros_like(lobe)
    other_ink[80:240, 145:210] = 1
    hard_safe = build_region_hard_safe_mask(lobe, {0: np.zeros_like(lobe), 1: other_ink}, 0, gap_px=15)

    reg = {"center": [85.0, 160.0], "translation": "测试台词", "font_size": 26, "direction": "v"}
    pt = _estimate_empty_lobe_center(lobe, reg, hard_safe_mask=hard_safe)
    assert pt is not None
    nx, ny = pt
    # Synthetic width is ~27px (`half_w ~ 13.5px`); right edge `nx + 13.5` must stay well left of `x = 130`!
    assert nx + 13.5 <= 120.0
    assert hard_safe[int(round(ny)), int(round(nx))] == 1


def test_same_pass_multi_region_centering_translates_inks_without_collision(tmp_path: Path) -> None:
    chapter = tmp_path / "waist_ch"
    inp = np.full((720, 820, 3), 120, dtype=np.uint8)
    # Two wide-waisted overlapping white lobes (`OO`) with dark outer border (`area < 0.22 * w * h`)
    cv2.ellipse(inp, (325, 360), (95, 130), 0, 0, 360, (20, 20, 20), -1)
    cv2.ellipse(inp, (475, 360), (95, 130), 0, 0, 360, (20, 20, 20), -1)
    cv2.ellipse(inp, (325, 360), (91, 126), 0, 0, 360, (252, 252, 252), -1)
    cv2.ellipse(inp, (475, 360), (91, 126), 0, 0, 360, (252, 252, 252), -1)

    # Hybrid case: Region #0 has rendered dark ink near left wall while Region #1 has no dark ink yet (synthetic footprint fallback).
    res = inp.copy()
    cv2.rectangle(res, (252, 280), (308, 440), (15, 15, 15), -1)

    regs = [
        {
            "lines": [[[250.0, 275.0], [310.0, 275.0], [310.0, 445.0], [250.0, 445.0]]],
            "center": [280.0, 360.0],
            "text": "右側のセリフ",
            "translation": "第一列台词[BR]第二列台词",
            "direction": "v",
            "font_size": 28,
            "line_spacing": 1.05,
        },
        {
            "lines": [[[490.0, 275.0], [550.0, 275.0], [550.0, 445.0], [490.0, 445.0]]],
            "center": [520.0, 360.0],
            "text": "左側のセリフ",
            "translation": "第三列台词[BR]第四列台词",
            "direction": "v",
            "font_size": 28,
            "line_spacing": 1.05,
        },
    ]
    p1 = _make_page_with_bubbles(chapter, "001.png", inp, regs, res_rgb=res)

    rep = run_closed_loop_bubble_centering(chapter, passes=1)
    assert "001.png" in rep
    items = {it["index"]: it["optical_center"] for it in rep["001.png"]}
    c0, c1 = items[0], items[1]
    # Each 2-column region is ~58px wide; centers must never collide across the shared waist!
    assert (c1[0] - c0[0]) >= 75.0
    _, saved = load_page_json(resolve_page_paths(p1))
    assert saved["regions"][0]["center"] == c0
    assert saved["regions"][1]["center"] == c1


def test_centering_page_and_region_subsets(tmp_path: Path) -> None:
    chapter = tmp_path / "sub_ch"
    inp = np.full((360, 480, 3), 140, dtype=np.uint8)
    # Two separate enclosed white bubbles on each page
    for cx_b in (130, 350):
        cv2.ellipse(inp, (cx_b, 180), (75, 110), 0, 0, 360, (20, 20, 20), -1)
        cv2.ellipse(inp, (cx_b, 180), (71, 106), 0, 0, 360, (252, 252, 252), -1)

    def _regs() -> list[dict[str, Any]]:
        return [
            {
                "lines": [[[135.0, 120.0], [185.0, 120.0], [185.0, 240.0], [135.0, 240.0]]],
                "center": [162.0, 180.0],  # +32px off-center inside left bubble (cx=130)
                "text": "あ",
                "translation": "台词甲",
                "direction": "v",
                "font_size": 26,
            },
            {
                "lines": [[[355.0, 120.0], [405.0, 120.0], [405.0, 240.0], [355.0, 240.0]]],
                "center": [382.0, 180.0],  # +32px off-center inside right bubble (cx=350)
                "text": "い",
                "translation": "台词乙",
                "direction": "v",
                "font_size": 26,
            },
        ]

    p1 = _make_page_with_bubbles(chapter, "001.png", inp, _regs())
    p2 = _make_page_with_bubbles(chapter, "002.png", inp, _regs())
    p3 = _make_page_with_bubbles(chapter, "003.png", inp, _regs())

    preview = compute_chapter_optical_centers(chapter, page_start=2, page_end=3, region_indices=[1])
    assert set(preview.keys()) == {"002.png", "003.png"}
    assert [it["index"] for it in preview["002.png"]] == [1]

    rep = center_bubbles_in_target(chapter, passes=1, pages=[2], region_indices=[1])
    assert set(rep.keys()) == {"002.png"}
    assert [it["index"] for it in rep["002.png"]] == [1]

    # Page 1, Page 3, and Region #0 on Page 2 must remain 100% untouched!
    assert load_page_json(resolve_page_paths(p1))[1]["regions"][1]["center"] == [382.0, 180.0]
    assert load_page_json(resolve_page_paths(p3))[1]["regions"][1]["center"] == [382.0, 180.0]
    p2_regs = load_page_json(resolve_page_paths(p2))[1]["regions"]
    assert p2_regs[0]["center"] == [162.0, 180.0]
    assert p2_regs[1]["center"][0] < 360.0

    # `center_bubbles_on_page` convenience helper on `003.png` Region #0 only
    p3_items = center_bubbles_on_page(p3, passes=1, region_indices=[0])
    assert [it["index"] for it in p3_items] == [0]
    p3_regs = load_page_json(resolve_page_paths(p3))[1]["regions"]
    assert p3_regs[0]["center"][0] < 140.0
    assert p3_regs[1]["center"] == [382.0, 180.0]


def test_tight_halo_polarity_arbitration_rescues_white_on_black_while_protecting_eyes_and_hair() -> None:
    # 1. White-on-black glyphs + 12px dark noise speck in highlight + enclosed horizontal dark counter inside white kanji!
    wb = np.full((240, 200, 3), 18, dtype=np.uint8)
    # Elongated vertical white strokes (`aspect < 0.65`) + large white kanji (`area > 550`) with enclosed black slit counter
    cv2.rectangle(wb, (86, 40), (98, 72), (250, 250, 250), -1)
    cv2.rectangle(wb, (78, 95), (110, 155), (250, 250, 250), -1)
    cv2.rectangle(wb, (84, 118), (104, 124), (12, 12, 12), -1)  # 20x6=120px dark counter inside white kanji!
    # Bright corner spot with 12px dark noise speck (`< 40px` standalone dark speck)
    cv2.circle(wb, (45, 45), 10, (248, 248, 248), -1)
    cv2.rectangle(wb, (43, 43), (47, 46), (15, 15, 15), -1)

    m_wb = extract_tight_halo_glyph_mask(wb, [30, 30, 140, 180], halo_dilate_px=3)
    assert m_wb[55, 92] > 0, "Counter-less white stroke missed due to Pass-1 early return!"
    assert m_wb[102, 92] > 0, "White kanji with dark counter missed!"

    # 2. Dark-core + white-halo glyph sitting on black hair (`luma=20`) — Pass 1 must win (0px bleed into black hair!)
    dh = np.full((220, 200, 3), 20, dtype=np.uint8)
    cv2.rectangle(dh, (74, 64), (126, 156), (252, 252, 252), -1)  # 6px white halo
    cv2.rectangle(dh, (80, 70), (120, 150), (12, 12, 12), -1)     # dark core
    m_dh = extract_tight_halo_glyph_mask(dh, [50, 40, 150, 180], halo_dilate_px=3)
    assert m_dh[110, 100] > 0
    assert m_dh[110, 62] == 0, "Polarity arbitration wrongly picked Pass 2 and dilated into black hair!"

    # 3. `test_fig5` geometry: dark-core+white-halo glyphs next to anime eye (`white sclera` + `black eyelid/pupil`) -> 0 eye px!
    eye_img = np.full((300, 360, 3), 205, dtype=np.uint8)
    cv2.ellipse(eye_img, (130, 150), (34, 20), 0, 0, 360, (250, 250, 250), -1)
    cv2.ellipse(eye_img, (130, 150), (34, 20), 0, 0, 360, (12, 12, 12), 4)
    cv2.circle(eye_img, (132, 150), 9, (10, 10, 10), -1)
    cv2.rectangle(eye_img, (230, 90), (278, 150), (255, 255, 255), -1)
    cv2.rectangle(eye_img, (237, 97), (271, 143), (15, 15, 15), -1)
    m_eye = extract_tight_halo_glyph_mask(eye_img, [100, 80, 300, 200], halo_dilate_px=3)
    assert int((m_eye[120:180, 90:170] > 0).sum()) == 0
    assert m_eye[120, 254] > 0


def test_aac_deduplication_and_cli_subset_and_force_yuzumarker_exit2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    aac = _load_aac_module()
    # Stale duplicated CV functions must no longer live inside `audit_and_compare.py`
    for stale_name in ("split_multilobe_cusp_bisector", "gestalt_complete_lobe", "compute_orthogonal_equal_margin_center"):
        assert not hasattr(aac, stale_name)
    # Retained skill helpers & delegating wrapper must work (including numpy quad support from `mtui_mcp.bubble_centering`)
    assert callable(aac._is_perspective_quad)
    assert callable(aac._perspective_quad_world_bbox)

    bub = np.full((420, 420), 120, dtype=np.uint8)
    cv2.circle(bub, (210, 210), 70, 252, -1)
    np_quad_reg = {
        "center": [210.0, 210.0],
        "direction": "v",
        "render_box_quad_local": np.array([[-20.0, -40.0], [20.0, -40.0], [20.0, 40.0], [-20.0, 40.0]]),
    }
    assert aac.partition_page_white_bubbles(bub, [np_quad_reg]) == {}
    assert 0 in aac.partition_page_white_bubbles(bub, [{"center": [210.0, 210.0], "direction": "v"}])

    # Verify CLI parser accepts `--pages`, `--page-start`, `--page-end`, `--region-indices`
    parser = aac._build_arg_parser()
    cb_args = parser.parse_args(
        [
            "center-bubbles",
            "--chapter-dir",
            str(tmp_path),
            "--pages",
            "2,005",
            "--page-start",
            "2",
            "--page-end",
            "6",
            "--region-indices",
            "0,3",
        ]
    )
    assert aac._parse_csv_pages_arg(cb_args.pages) == [2, "005"]
    assert aac._parse_csv_region_indices_arg(cb_args.region_indices) == [0, 3]
    assert (cb_args.page_start, cb_args.page_end) == (2, 6)

    # Verify `cmd_qa_audit --force-yuzumarker` shuts down worker in `finally:`, keeps pure JSON stdout, and exits `2` on failure
    import mtui_mcp.qa_auditor as qa_mod
    import mtui_mcp.worker.client as wc_mod

    shutdown_calls: list[int] = []

    class _DummyWorker:
        def shutdown(self) -> None:
            shutdown_calls.append(1)

    captured_kwargs: dict[str, Any] = {}

    def _fake_run_qa_audit(target, **kwargs):
        captured_kwargs.update(kwargs)
        return {
            "page_count": 1,
            "error_count": 0,
            "warning_count": 0,
            "pages": [],
            "yuzumarker_scan": {
                "force_requested": bool(kwargs.get("force_yuzumarker")),
                "attempted": False,
                "succeeded": False,
                "models_available": False,
                "error": "YuzuMarker ckpt missing",
            },
        }

    monkeypatch.setattr(wc_mod, "get_worker_client", lambda: _DummyWorker())
    monkeypatch.setattr(qa_mod, "run_qa_audit", _fake_run_qa_audit)

    out_json = tmp_path / "qa_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_and_compare.py",
            "qa-audit",
            "--chapter-dir",
            str(tmp_path),
            "--out-json",
            str(out_json),
            "--force-yuzumarker",
            "--pages",
            "1,3",
            "--page-start",
            "1",
            "--page-end",
            "4",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        aac.main()
    assert exc_info.value.code == 2
    assert len(shutdown_calls) == 1
    assert captured_kwargs["pages"] == [1, 3]
    assert (captured_kwargs["page_start"], captured_kwargs["page_end"]) == (1, 4)

    io_cap = capsys.readouterr()
    parsed_stdout = json.loads(io_cap.out)
    assert parsed_stdout["saved_json_path"] == str(out_json)
    assert "YuzuMarker ckpt missing" in io_cap.err
