"""Phase 2 (Narrowed Bucket 2-B) adversarial unit & regression tests for `qa_auditor.py`.

Covers:
1. `2.5`: `yuzumarker_font_mismatch` Gate A 100% preserved (`0.83`-conf emits `error`), while `diff_qa_audits`
   treats `<0.90` non-false-Songti overrides as non-blocking (`newly_introduced_unlocked_ym_overrides`) and
   blocks `>=0.90` (`[LOCKED>=0.90]`) as well as `is_false_songti=True` (`<0.90` false Songti).
2. `2.7-a`: Page-adaptive `sw_frameless_cut` (`default_stroke_width=0.20` preserved, `0.25` frameless skipped),
   Gate A catching residual ink inside 3-edge-clipped banners & radial flash bubbles (`in_enclosed_bubble=False`),
   and `diff_qa_audits` treating open-background residual ink as non-blocking while blocking enclosed-bubble regressions.
3. `2.7-b`: `unfilled_connected_lobe` `perp_waist_ratio <= 0.90` on `MORPH_CLOSE(sub_comp, ELLIPSE(19, 19))` +
   frameless skip — catching shallow `OO` with `'あ'` / `'……'`, double spiky scream bubbles, and stepped diagonal
   chambers while rejecting 36-tooth single jagged scream bubbles and smooth single ovals.
4. `2.8-b`: `frameless_overmasked_artwork` un-haloed tight stroke reference (`|sub_tb - bg_med| >= 42` dilated `15x15`
   inside `[x1-6..x2+6, y1-6..y2+6]`) — passing clean tight stroke masks (`0` errors) while catching sloppy `2,100px+`
   bloated masks over dark screentone linework with `erase_rects` remediation instead of `tight_halo_rects`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from mtui_mcp.font_detector import CACHE_VERSION, region_bbox_signature, save_font_detection_cache_atomic
from mtui_mcp.local_inpaint import extract_tight_halo_glyph_mask
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import (
    encode_mask_base64,
    region_bbox_xyxy,
    save_page_json_atomic,
    save_rgb_image_atomic,
)
from mtui_mcp.qa_auditor import (
    _compute_page_frameless_sw_cut,
    _detect_residual_ink_around_regions,
    _detect_structural_and_border_cv_issues,
    audit_single_page,
    diff_qa_audits,
    run_qa_audit,
)


def _rect_lines(x1: float, y1: float, x2: float, y2: float) -> list[list[list[float]]]:
    return [[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]]


def test_2_5_yuzumarker_gate_a_preserved_and_diff_qa_audits_locked_threshold(tmp_path: Path) -> None:
    """`2.5`: Gate A still flags `0.83`-conf mismatch as `error`, while `diff_qa_audits` only blocks `>=0.90` or `is_false_songti`."""
    folder = tmp_path / "ym_2b"
    folder.mkdir()
    img_p = folder / "001.png"

    page = np.full((520, 620, 3), 255, dtype=np.uint8)
    for bx1, bx2 in ((40, 200), (230, 390), (420, 580)):
        cv2.rectangle(page, (bx1, 60), (bx2, 420), (12, 12, 12), 3)
        for y0 in range(110, 350, 44):
            cv2.rectangle(page, (bx1 + 55, y0), (bx1 + 95, y0 + 28), (15, 15, 15), 3)

    Image.fromarray(page).save(img_p)
    paths = resolve_page_paths(img_p)
    mask = np.zeros((520, 620), dtype=np.uint8)
    for bx1 in (40, 230, 420):
        mask[100:385, bx1 + 45 : bx1 + 108] = 255
    inp = page.copy()
    inp[mask > 0] = 255
    save_rgb_image_atomic(inp, paths.inpainted_path)
    save_rgb_image_atomic(inp, paths.rendered_output_path)

    reg0 = {
        "lines": _rect_lines(85, 105, 150, 375),
        "text": "ほんとうに大丈夫かな",
        "translation": "真的没问题吗",
        "font_family": "FZZhunYuan-M02",
        "font_size": 28,
        "direction": "v",
    }
    reg1 = {
        "lines": _rect_lines(275, 105, 340, 375),
        "text": "絶対に許さないぞ",
        "translation": "绝对不会原谅你",
        "font_family": "FZZhunYuan-M02",
        "font_size": 28,
        "direction": "v",
    }
    reg2 = {
        "lines": _rect_lines(465, 105, 530, 375),
        "text": "そうかもしれないね",
        "translation": "也许是这样吧",
        "font_family": "FZHei-B01",
        "font_size": 28,
        "direction": "v",
    }
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(mask), "regions": [reg0, reg1, reg2]},
        auto_initial_snapshot=False,
    )

    ym_cache = {
        "version": CACHE_VERSION,
        "pages": {
            "001": {
                "by_bbox_sig": {
                    # Region #0: unlocked 0.83 ROUND_GOTHIC prediction
                    region_bbox_signature(region_bbox_xyxy(reg0)): {
                        "pred_family": "ROUND_GOTHIC",
                        "pred_conf": 0.83,
                        "family_probs": {"ROUND_GOTHIC": 0.83, "ANTIQUE": 0.17, "MINCHO": 0.0},
                        "top_fonts": [{"font": "FOT-SeuratProN-DB", "prob": 0.52, "family": "ROUND_GOTHIC"}],
                        "bold_prob": 0.10,
                        "heavy_prob": 0.02,
                        "n_clean_chars": 8,
                    },
                    # Region #1: locked 0.93 ROUND_GOTHIC prediction (`[LOCKED>=0.90]`)
                    region_bbox_signature(region_bbox_xyxy(reg1)): {
                        "pred_family": "ROUND_GOTHIC",
                        "pred_conf": 0.93,
                        "family_probs": {"ROUND_GOTHIC": 0.93, "ANTIQUE": 0.07, "MINCHO": 0.0},
                        "top_fonts": [{"font": "FOT-SeuratProN-DB", "prob": 0.78, "family": "ROUND_GOTHIC"}],
                        "bold_prob": 0.10,
                        "heavy_prob": 0.02,
                        "n_clean_chars": 8,
                    },
                    # Region #2: 0.72 ANTIQUE prediction (`MINCHO = 0.02 < 0.15`) -> switching to Songti triggers `is_false_songti=True`
                    region_bbox_signature(region_bbox_xyxy(reg2)): {
                        "pred_family": "ANTIQUE",
                        "pred_conf": 0.72,
                        "family_probs": {"ANTIQUE": 0.72, "KAKU_GOTHIC": 0.26, "MINCHO": 0.02},
                        "top_fonts": [{"font": "FOT-NewCezannePro-M", "prob": 0.44, "family": "ANTIQUE"}],
                        "bold_prob": 0.15,
                        "heavy_prob": 0.03,
                        "n_clean_chars": 8,
                    },
                },
                "by_ridx": {},
            }
        },
    }
    save_font_detection_cache_atomic(paths.work_dir, ym_cache)

    before_rep = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)
    assert before_rep["error_count"] == 0

    # Case A: Visual verifier overrides ONLY Region #0 (`pred_conf=0.83 < 0.90`) from `FZZhunYuan-M02` -> `FZHei-B01`
    reg0_override = {**reg0, "font_family": "FZHei-B01"}
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(mask), "regions": [reg0_override, reg1, reg2]},
        auto_initial_snapshot=False,
    )
    after_unlocked = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)
    # Gate A MUST remain 100% unchanged (`severity == 'error'` on `0.83` mismatch!)
    ym_iss_0 = [
        i
        for i in after_unlocked["pages"][0]["issues"]
        if i["category"] == "yuzumarker_font_mismatch" and i["region_index"] == 0
    ]
    assert len(ym_iss_0) == 1
    assert ym_iss_0[0]["severity"] == "error"
    assert ym_iss_0[0]["is_false_songti"] is False
    assert ym_iss_0[0]["metrics"]["pred_conf"] == 0.83
    assert ym_iss_0[0]["metrics"]["is_false_songti"] is False

    # Gate B (`diff_qa_audits`) MUST allow this `<0.90` non-false-Songti visual override without blocking!
    diff_unlocked = diff_qa_audits(before_rep, after_unlocked)
    assert diff_unlocked["passed"] is True
    assert diff_unlocked["newly_introduced_error_count"] == 0
    assert len(diff_unlocked["newly_introduced_unlocked_ym_overrides"]) == 1
    assert diff_unlocked["non_blocking_override_count"] == 1

    # Case B: Overriding `[LOCKED>=0.90]` Region #1 (`pred_conf=0.93`) MUST be blocked by `diff_qa_audits`!
    reg1_bad = {**reg1, "font_family": "FZHei-B01"}
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(mask), "regions": [reg0_override, reg1_bad, reg2]},
        auto_initial_snapshot=False,
    )
    after_locked_violation = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)
    diff_locked = diff_qa_audits(before_rep, after_locked_violation)
    assert diff_locked["passed"] is False
    assert diff_locked["newly_introduced_error_count"] == 1
    assert diff_locked["newly_introduced_high_conf_yuzumarker_count"] == 1
    assert diff_locked["newly_introduced_errors"][0]["region_index"] == 1

    # Case C: Switching Region #2 (`pred_conf=0.72 < 0.90`, `MINCHO=0.02`) to Songti (`is_false_songti=True`) MUST also be blocked!
    reg2_false_songti = {**reg2, "font_family": "FZYaSong-DB-GBK"}
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(mask), "regions": [reg0, reg1, reg2_false_songti]},
        auto_initial_snapshot=False,
    )
    after_false_songti = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)
    diff_songti = diff_qa_audits(before_rep, after_false_songti)
    assert diff_songti["passed"] is False
    assert diff_songti["newly_introduced_error_count"] == 1
    assert diff_songti["newly_introduced_errors"][0]["region_index"] == 2
    assert diff_songti["newly_introduced_errors"][0]["is_false_songti"] is True


def test_2_7a_residual_ink_clipped_banner_preserved_frameless_skipped_and_diff_gate() -> None:
    """`2.7-a`: 3-edge-clipped banners & radial flash bubbles keep Gate A residual-ink errors (`default_stroke_width=0.20` included),
    `0.25` frameless regions are skipped, and `diff_qa_audits` only exempts `in_enclosed_bubble=False` open-bg restorations."""
    h, w = 520, 440
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    # Panel below y=155 is dark gray so `[0..440, 0..155]` is a 3-edge-clipped top white banner (`edges0 == 3`, NOT in `in_bubble_set`)!
    base[158:330, :] = 60
    cv2.line(base, (0, 155), (w - 1, 155), (10, 10, 10), 4)
    # Missed raw `――` dash inside the 3-edge-clipped top banner (`pad_x=16` around `180..230` -> inside `164..246`)
    cv2.rectangle(base, (232, 52), (239, 88), (15, 15, 15), -1)

    # Bottom section `y=335..520`: open white sky (`edges0 == 3`, no bubble border) with dark raindrop/hair speck near Region #1
    cv2.line(base, (0, 333), (w - 1, 333), (10, 10, 10), 3)
    cv2.rectangle(base, (107, 405), (114, 445), (18, 18, 18), -1)

    # Also an enclosed bubble at `[260..410, 355..500]` (`in_enclosed_bubble == True`) for Region #2
    cv2.rectangle(base, (260, 355), (410, 500), (10, 10, 10), 3)
    cv2.rectangle(base, (352, 400), (359, 436), (15, 15, 15), -1)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[35:125, 178:228] = 255
    mask[380:475, 58:103] = 255
    mask[380:475, 298:348] = 255
    inp = base.copy()
    inp[mask > 0] = 255

    # Verify adaptive cutoff preserves `default_stroke_width=0.20` bubbles while treating `0.25` as frameless!
    regs = [
        {
            "lines": _rect_lines(180, 40, 230, 120),
            "text": "――まさか",
            "translation": "——难道说",
            "direction": "v",
            "stroke_width": 0.20,  # `TextBlock.default_stroke_width = 0.20` on clipped banner!
        },
        {
            "lines": _rect_lines(60, 385, 105, 470),
            "text": "ざわ",
            "translation": "嘈杂",
            "direction": "v",
            "stroke_width": 0.25,  # Frameless stroked region!
        },
        {
            "lines": _rect_lines(300, 385, 350, 470),
            "text": "――行くぞ",
            "translation": "——上吧",
            "direction": "v",
            "stroke_width": 0.20,
        },
    ]
    sw_cut = _compute_page_frameless_sw_cut(regs)
    assert 0.22 <= sw_cut < 0.25

    findings = _detect_residual_ink_around_regions(base, inp, mask, regs)
    by_ridx = {f["region_index"]: f for f in findings}
    assert 0 in by_ridx and by_ridx[0]["severity"] == "error", "3-edge-clipped banner (`sw=0.20`) residual ink MUST be caught in Gate A!"
    assert by_ridx[0]["metrics"]["in_enclosed_bubble"] is False
    assert 1 not in by_ridx, "Frameless `stroke_width=0.25` region MUST be skipped!"
    assert 2 in by_ridx and by_ridx[2]["metrics"]["in_enclosed_bubble"] is True

    # Single-region splash page with ONLY `stroke_width=0.25` MUST also be skipped (`sw_cut == 0.22`)!
    splash_findings = _detect_residual_ink_around_regions(base, inp, mask, [regs[1]])
    assert splash_findings == []

    # Gate B `diff_qa_audits`: open-background (`in_enclosed_bubble=False`) newly appearing residual ink is non-blocking,
    # whereas enclosed-bubble (`in_enclosed_bubble=True`) newly appearing residual ink BLOCKS!
    before_rep = {"pages": [{"page_name": "001.png", "issues": []}]}
    after_open_only = {"pages": [{"page_name": "001.png", "issues": [by_ridx[0]]}]}
    diff_open = diff_qa_audits(before_rep, after_open_only)
    assert diff_open["passed"] is True
    assert diff_open["newly_introduced_error_count"] == 0
    assert len(diff_open["newly_introduced_open_bg_residual_ink_overrides"]) == 1

    after_enclosed = {"pages": [{"page_name": "001.png", "issues": [by_ridx[0], by_ridx[2]]}]}
    diff_enc = diff_qa_audits(before_rep, after_enclosed)
    assert diff_enc["passed"] is False
    assert diff_enc["newly_introduced_error_count"] == 1
    assert diff_enc["newly_introduced_errors"][0]["region_index"] == 2


def _run_lobe_case(
    bubble_fill_fn: Any,
    erased_glyph_rects: list[tuple[int, int, int, int]],
    reg_box: tuple[int, int, int, int],
    *,
    stroke_width: float = 0.07,
    canvas_wh: tuple[int, int] = (640, 560),
) -> list[dict[str, Any]]:
    cw, ch = canvas_wh
    # Dark panel background so bubble contour has crisp enclosed dark border
    base = np.full((ch, cw, 3), 40, dtype=np.uint8)
    bub = np.zeros((ch, cw), dtype=np.uint8)
    bubble_fill_fn(bub)
    base[bub > 0] = 255

    mask = np.zeros((ch, cw), dtype=np.uint8)
    for gx1, gy1, gx2, gy2 in erased_glyph_rects:
        cv2.rectangle(base, (gx1, gy1), (gx2, gy2), (12, 12, 12), -1)
        mask[max(0, gy1 - 3) : min(ch, gy2 + 3), max(0, gx1 - 3) : min(cw, gx2 + 3)] = 255

    inp = base.copy()
    inp[mask > 0] = 255
    rendered = inp.copy()
    rx1, ry1, rx2, ry2 = reg_box
    cv2.rectangle(rendered, (rx1 + 8, ry1 + 12), (rx2 - 8, ry2 - 12), (15, 15, 15), 3)

    regs = [
        {
            "lines": _rect_lines(*reg_box),
            "text": "テスト台詞です",
            "translation": "测试台词",
            "font_family": "FZHei-B01",
            "font_size": 28,
            "direction": "v",
            "stroke_width": stroke_width,
        }
    ]
    issues = _detect_structural_and_border_cv_issues(base, inp, mask, regs, rendered_rgb=rendered)
    return [i for i in issues if i["category"] == "unfilled_connected_lobe"]


def test_2_7b_unfilled_connected_lobe_perp_waist_ratio_and_frameless_skip() -> None:
    """`2.7-b`: `perp_waist_ratio <= 0.90` catches shallow `OO` (`'あ'`/`'……'`), double spiky scream, and stepped ovals
    while rejecting 36-tooth single jagged scream bubbles, smooth single ovals, and `0.25` frameless regions."""
    # 1. TRUE POSITIVE: Wide-waist shallow `OO` connected bubble with small single-kana `'あ'` (~96px ink) in left chamber
    tp_oo_kana = _run_lobe_case(
        lambda b: (
            cv2.ellipse(b, (220, 270), (95, 128), 0, 0, 360, 255, -1),
            cv2.ellipse(b, (355, 270), (95, 128), 0, 0, 360, 255, -1),
        ),
        erased_glyph_rects=[(204, 256, 212, 268), (340, 210, 368, 325)],  # 8x12=96px `'あ'` in left lobe!
        reg_box=(325, 195, 385, 340),
    )
    assert len(tp_oo_kana) >= 1 and tp_oo_kana[0]["metrics"]["perp_waist_ratio"] <= 0.90

    # 2. TRUE POSITIVE: Narrow `……` ellipsis column (~90px total across 2 dot-groups) in left chamber of `OO` bubble
    tp_ellipsis = _run_lobe_case(
        lambda b: (
            cv2.ellipse(b, (215, 270), (92, 125), 0, 0, 360, 255, -1),
            cv2.ellipse(b, (355, 270), (92, 125), 0, 0, 360, 255, -1),
        ),
        erased_glyph_rects=[(210, 245, 216, 253), (210, 260, 216, 268), (340, 210, 368, 325)],  # 6x8*2=96px `……`
        reg_box=(325, 195, 385, 340),
    )
    assert len(tp_ellipsis) >= 1

    # 3. TRUE POSITIVE: Double spiky scream bubble (`双爆炸框`, >=8 inward sawtooth cusps + `ry=68` bridge)
    def _draw_double_spiky(b: np.ndarray) -> None:
        for cx_b, rx_b, ry_b in ((205, 108, 128), (425, 112, 132)):
            pts = [
                [
                    int(cx_b + rx_b * (1.0 if k % 2 == 0 else 0.78) * math.cos(2 * math.pi * k / 36)),
                    int(270 + ry_b * (1.0 if k % 2 == 0 else 0.78) * math.sin(2 * math.pi * k / 36)),
                ]
                for k in range(36)
            ]
            cv2.fillPoly(b, [np.array(pts, dtype=np.int32)], 255)
        cv2.ellipse(b, (315, 270), (48, 68), 0, 0, 360, 255, -1)

    tp_double_spiky = _run_lobe_case(
        _draw_double_spiky,
        erased_glyph_rects=[(190, 225, 218, 315), (410, 220, 438, 320)],
        reg_box=(395, 205, 455, 335),
    )
    assert len(tp_double_spiky) >= 1

    # 4. TRUE POSITIVE: Stepped diagonal 2-chamber connected bubble (`is_stepped_pair=True`)
    tp_stepped = _run_lobe_case(
        lambda b: (
            cv2.ellipse(b, (355, 205), (95, 122), 0, 0, 360, 255, -1),
            cv2.ellipse(b, (240, 350), (95, 122), 0, 0, 360, 255, -1),
        ),
        erased_glyph_rects=[(225, 305, 255, 395), (340, 160, 370, 250)],
        reg_box=(325, 150, 385, 260),
    )
    assert len(tp_stepped) >= 1

    # 5. TRUE NEGATIVE: Single 36-tooth jagged scream bubble (`单爆炸框`) with outer column erased 80px+ from center!
    def _draw_single_spiky(b: np.ndarray) -> None:
        pts = [
            [
                int(310 + 145 * (1.0 if k % 2 == 0 else 0.78) * math.cos(2 * math.pi * k / 36)),
                int(270 + 160 * (1.0 if k % 2 == 0 else 0.78) * math.sin(2 * math.pi * k / 36)),
            ]
            for k in range(36)
        ]
        cv2.fillPoly(b, [np.array(pts, dtype=np.int32)], 255)

    tn_single_spiky = _run_lobe_case(
        _draw_single_spiky,
        erased_glyph_rects=[(375, 210, 395, 305), (275, 220, 305, 325)],
        reg_box=(260, 210, 320, 335),
    )
    assert tn_single_spiky == [], f"Single 36-tooth scream bubble MUST NOT false-fire unfilled_connected_lobe: {tn_single_spiky}"

    # 6. TRUE NEGATIVE: Single smooth wide oval bubble with staggered outer column erased 80px+ from center
    tn_single_oval = _run_lobe_case(
        lambda b: cv2.ellipse(b, (310, 270), (135, 160), 0, 0, 360, 255, -1),
        erased_glyph_rects=[(378, 195, 398, 285), (270, 235, 300, 335)],
        reg_box=(255, 225, 315, 345),
    )
    assert tn_single_oval == [], f"Single smooth oval MUST NOT false-fire unfilled_connected_lobe: {tn_single_oval}"

    # 7. TRUE NEGATIVE: Frameless stroked region (`stroke_width=0.25`) skipped even over enclosed white shape
    tn_frameless = _run_lobe_case(
        lambda b: (
            cv2.ellipse(b, (220, 270), (95, 128), 0, 0, 360, 255, -1),
            cv2.ellipse(b, (355, 270), (95, 128), 0, 0, 360, 255, -1),
        ),
        erased_glyph_rects=[(204, 250, 222, 300), (340, 210, 368, 325)],
        reg_box=(325, 195, 385, 340),
        stroke_width=0.25,
    )
    assert tn_frameless == []


def test_2_8b_frameless_overmasked_artwork_unhaloed_tight_reference(tmp_path: Path) -> None:
    """`2.8-b`: Un-haloed dark glyphs over textured gray screentone (`tight_halo == 0px`) pass when cleanly masked
    along strokes, but trigger `frameless_overmasked_artwork` (recommending `erase_rects`, NOT `tight_halo_rects`)
    when a sloppy `2,100px+` mask wipes surrounding screentone speed lines."""
    folder = tmp_path / "unhaloed_ch"
    folder.mkdir()
    img_p = folder / "001.png"

    h, w = 440, 420
    raw = np.full((h, w, 3), 132, dtype=np.uint8)
    # Textured background speed-lines / cross-hatching around `[130..290, 90..350]` (NO white halo anywhere!)
    for y_line in range(85, 365, 9):
        cv2.line(raw, (110, y_line), (310, y_line + 6), (92, 92, 92), 2)
    # Un-haloed black vertical Japanese glyphs inside `[192..228, 120..310]` (`luma=14` directly touching `132/92` tone!)
    stroke_mask_gt = np.zeros((h, w), dtype=np.uint8)
    for cy in (148, 215, 282):
        cv2.rectangle(raw, (196, cy - 18), (224, cy + 18), (14, 14, 14), 5)
        cv2.line(raw, (196, cy), (224, cy), (14, 14, 14), 4)
        cv2.rectangle(stroke_mask_gt, (193, cy - 21), (227, cy + 21), 255, -1)

    # Confirm `extract_tight_halo_glyph_mask` genuinely finds `<60px` (`0px`) on this un-haloed artwork!
    halo_m = extract_tight_halo_glyph_mask(raw, [140, 96, 280, 334], halo_dilate_px=6)
    assert int(np.sum(halo_m > 0)) < 60

    Image.fromarray(raw).save(img_p)
    paths = resolve_page_paths(img_p)
    reg = {
        "lines": _rect_lines(192, 120, 228, 310),
        "text": "逃げるな",
        "translation": "别想逃",
        "font_family": "FZHei-B01",
        "font_size": 36,
        "direction": "v",
        "stroke_width": 0.25,
    }

    # Case A: Clean tight stroke mask (`stroke_mask_gt`, ~4px around un-haloed glyphs) -> `0` overmasked errors!
    clean_inp = raw.copy()
    clean_inp[stroke_mask_gt > 0] = 132
    save_rgb_image_atomic(clean_inp, paths.inpainted_path)
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(stroke_mask_gt), "regions": [reg]},
        auto_initial_snapshot=False,
    )
    rep_clean = audit_single_page(resolve_page_paths(img_p), check_inpaint_cv=True, check_font_glyphs=False)
    over_clean = [i for i in rep_clean["issues"] if i["category"] == "frameless_overmasked_artwork"]
    assert over_clean == [], f"Cleanly masked un-haloed region MUST NOT trigger frameless_overmasked_artwork: {over_clean}"

    # Case B: Sloppy bloated rectangular mask (`[150..270, 105..325]` = `26,400px`, >`2,100px` excess) wiping speed lines!
    sloppy_mask = np.zeros((h, w), dtype=np.uint8)
    sloppy_mask[105:325, 150:270] = 255
    sloppy_inp = raw.copy()
    # Gentle neural-LaMa-like tone variation (`grad_i ~ 8 >= 4.5` so Check 7a `flat_scar` doesn't preempt Check 7b `frameless_overmasked_artwork`,
    # while sharp raw speed lines `grad_b >= 90` were wiped down to `< 0.45 * grad_b`!)
    yy, xx = np.mgrid[105:325, 150:270]
    lama_like = np.clip(126.0 + 14.0 * np.sin(yy / 7.0) + 10.0 * np.cos(xx / 9.0), 95, 165).astype(np.uint8)
    sloppy_inp[105:325, 150:270] = lama_like[:, :, None]
    save_rgb_image_atomic(sloppy_inp, paths.inpainted_path)
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(sloppy_mask), "regions": [reg]},
        auto_initial_snapshot=False,
    )
    rep_sloppy = audit_single_page(resolve_page_paths(img_p), check_inpaint_cv=True, check_font_glyphs=False)
    over_sloppy = [i for i in rep_sloppy["issues"] if i["category"] == "frameless_overmasked_artwork"]
    assert len(over_sloppy) == 1
    assert over_sloppy[0]["severity"] == "error"
    assert over_sloppy[0]["unhaloed_fallback"] is True
    assert over_sloppy[0]["metrics"]["overmasked_px"] >= 2100
    assert "erase_rects" in over_sloppy[0]["message"]
    assert "do NOT use `tight_halo_rects`" in over_sloppy[0]["message"]
    assert "suggested_tight_halo_rect_xyxy" not in over_sloppy[0]


def test_radial_flash_residual_ink_and_dense_unhaloed_bbox_bg_median(tmp_path: Path) -> None:
    """Verify radial flash bubbles (`ring_dark < 0.28`) and `disable_font_border=True` keep Gate A residual-ink checks,
    and dense un-haloed glyphs (`>55%` fill inside tight bbox) never invert `bg_med` in Check 7b."""
    h, w = 360, 360
    # Open white radial flash interior (`edges0 == 0` on light screentone `205 >= 175`, so `ring_dark == 0.0 < 0.28` -> `in_enclosed_bubble == False`!)
    base = np.full((h, w, 3), 205, dtype=np.uint8)
    cv2.circle(base, (180, 180), 115, (255, 255, 255), -1)
    cv2.rectangle(base, (206, 155), (213, 195), (15, 15, 15), -1)  # Missed raw ink inside radial flash!
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[130:230, 155:205] = 255
    inp = base.copy()
    inp[mask > 0] = 255

    # Both `stroke_width=0.15` AND `stroke_width=0.25, disable_font_border=True` must catch residual ink in Gate A!
    for reg_cfg in (
        {"stroke_width": 0.15},
        {"stroke_width": 0.25, "disable_font_border": True},
    ):
        reg = {
            "lines": _rect_lines(160, 135, 202, 225),
            "text": "――えっ",
            "translation": "——咦",
            "direction": "v",
            **reg_cfg,
        }
        res = _detect_residual_ink_around_regions(base, inp, mask, [reg])
        assert len(res) == 1 and res[0]["severity"] == "error"
        assert res[0]["metrics"]["in_enclosed_bubble"] is False

    # Dense (>55% ink fill inside tight bbox) un-haloed glyph on dark coat (`luma=32`) with white strokes (`luma=245`):
    # clean mask over the dense glyph must NOT invert `bg_med` or trigger `frameless_overmasked_artwork`!
    img_p = tmp_path / "dense_coat.png"
    coat = np.full((320, 320, 3), 32, dtype=np.uint8)
    for y_l in range(60, 260, 8):
        cv2.line(coat, (80, y_l), (240, y_l + 4), (68, 68, 68), 2)
    # Dense un-haloed bright glyph block filling >60% of `[142..178, 120..200]` (surrounded by `32/68` dark coat, NO black halo!)
    cv2.rectangle(coat, (144, 122), (176, 198), (242, 242, 242), -1)
    cv2.rectangle(coat, (154, 140), (166, 180), (32, 32, 32), -1)
    Image.fromarray(coat).save(img_p)
    paths = resolve_page_paths(img_p)
    tight_coat_m = np.zeros((320, 320), dtype=np.uint8)
    tight_coat_m[118:202, 140:180] = 255
    coat_inp = coat.copy()
    coat_inp[tight_coat_m > 0] = 32
    save_rgb_image_atomic(coat_inp, paths.inpainted_path)
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {
            "mask_raw": encode_mask_base64(tight_coat_m),
            "regions": [
                {
                    "lines": _rect_lines(142, 120, 178, 200),
                    "text": "ドン",
                    "translation": "咚",
                    "font_family": "FZHei-B01",
                    "font_size": 40,
                    "direction": "v",
                    "stroke_width": 0.25,
                }
            ],
        },
        auto_initial_snapshot=False,
    )
    rep_coat = audit_single_page(resolve_page_paths(img_p), check_inpaint_cv=True, check_font_glyphs=False)
    assert [i for i in rep_coat["issues"] if i["category"] == "frameless_overmasked_artwork"] == []

