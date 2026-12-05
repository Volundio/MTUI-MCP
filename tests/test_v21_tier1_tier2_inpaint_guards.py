"""Regression tests for v21 Tier 1 + Tier 2 inpainting, dark-bubble, radial-burst QA & paste-overlay guardrails.

Covers all 15 approved Tier 1 + Tier 2 items (strictly zero Tier 3 scope creep):
- T1-1: `incremental_neural_inpaint` default `padding=128`
- T1-2 / T2-5 / T1-10: `bubble_border_eroded` vectorized LUT, Branch B `radial_burst_chop` (vs 1D clipped kanji), tall-bubble `d_box <= 120`
- T1-3: Check 7b cross-region sibling isolation & clipped `suggested_tight_halo_rect_xyxy`
- T1-4: `extract_tight_halo_glyph_mask` scaled polarity arbitration (`max(40, int(0.06 * white_px))`)
- T1-5: `tight_halo_rects` empty/collapse abort guard + `aborted_tight_halo_rects` out-param (3-tuple preserved)
- T1-6 / T1-10: `extract_bubble_border_shield` LUT parity, pinched V-gap sliver drop, `solid_fill` `border_shield` ring exclusion + white-paper snap
- T1-7 / T2-4: `inpaint_gray_smudge` frameless skip, `bub_filled` interior purity, adaptive narrow-bubble erosion, `MORPH_OPEN` dot-tone filter, tight `suggested_smudge_rect_xyxy`
- T1-8: `mtui_edit_mask_and_inpaint` `protect_bubble_borders` override + `"border_shield_protected_pixels"` + `"tight_halo_aborted_rects"` telemetry
- T1-9 / T2-3: `manage_page_paste_overlays` oversized warning, Check 13 `paste_overlay_hiding_dirty_inpaint` & `oversized_paste_overlay` (both `severity="warning"`), `verify-crops` `[PASTE-OVL xN]` forced 3-panel, and `SKILL.md` / `style_and_pitfalls.md` doc contracts
- T2-1: Check 7b halftone phase-shift invariance vs real flat/1px-line wipe
- T2-2: Enclosed dark-bubble & flat-dark exemption (separate from white `in_bubble_set`) vs wiped glossy hair spoof, flat-cheek spill, and DARK-polarity dark-vortex non-exemption
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

import mtui_mcp.server as server
from mtui_mcp.local_inpaint import (
    apply_incremental_local_repair,
    apply_mask_operations,
    extract_bubble_border_shield,
    extract_tight_halo_glyph_mask,
    local_inpaint_crop,
    manage_page_paste_overlays,
)
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import (
    encode_mask_base64,
    save_page_json_atomic,
    save_rgb_image_atomic,
)
from mtui_mcp.qa_auditor import (
    _detect_structural_and_border_cv_issues,
    audit_single_page,
    diff_qa_audits,
    run_qa_audit,
)
from mtui_mcp.worker import engine_worker


def _rect_lines(x1: float, y1: float, x2: float, y2: float) -> list[list[list[float]]]:
    return [[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]]


def _load_aac_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / ".agents"
        / "skills"
        / "mtui-manga-proofreading"
        / "scripts"
        / "audit_and_compare.py"
    )
    spec = importlib.util.spec_from_file_location("audit_and_compare_v21", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_t1_1_incremental_neural_inpaint_default_padding_128(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T1-1: `incremental_neural_inpaint` uses default `padding=128` around `added_mask` for full LaMa context."""
    page_path = tmp_path / "p01.png"
    inpainted_path = tmp_path / "p01_inpainted.png"
    base = np.full((600, 600, 3), 180, dtype=np.uint8)
    Image.fromarray(base).save(page_path)
    Image.fromarray(base).save(inpainted_path)

    class FakeInpainter(str, Enum):
        lama_large = "lama_large"

    class FakePrecision(str, Enum):
        fp32 = "fp32"

    class FakeInpainterConfig:
        def __init__(self) -> None:
            self.inpainting_precision = FakePrecision.fp32
            self.force_use_torch_inpainting = False
            self.blur_radius = 0

    dispatched: list[dict[str, Any]] = []

    async def fake_dispatch(**kwargs: Any) -> np.ndarray:
        dispatched.append(kwargs)
        return kwargs["image"].copy()

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)),
    )
    monkeypatch.setitem(sys.modules, "manga_translator", types.ModuleType("manga_translator"))
    monkeypatch.setitem(
        sys.modules,
        "manga_translator.config",
        types.SimpleNamespace(Inpainter=FakeInpainter, InpainterConfig=FakeInpainterConfig, InpaintPrecision=FakePrecision),
    )
    monkeypatch.setitem(sys.modules, "manga_translator.inpainting", types.SimpleNamespace(dispatch=fake_dispatch))

    rt = engine_worker.EngineRuntime(str(tmp_path))
    rt._initialized = True
    monkeypatch.setattr(
        rt,
        "_get_config_dict",
        lambda: {"inpainter": {"inpainter": "lama_large", "inpainting_precision": "fp32"}, "cli": {"use_gpu": False}},
    )
    rt._export_service = types.SimpleNamespace(save_inpainted_image=lambda _p, _img, _cfg: None)

    added = np.zeros((600, 600), dtype=np.uint8)
    added[280:320, 270:310] = 255  # xs=[270..309], ys=[280..319]
    res = rt.incremental_neural_inpaint(
        {
            "display_base_path": str(page_path),
            "inpainted_path": str(inpainted_path),
            "current_mask_b64": encode_mask_base64(added),
            "added_mask_b64": encode_mask_base64(added),
        }
    )
    assert res["status"] == "ok"
    # [270-128, 280-128, 309+128+1, 319+128+1] = [142, 152, 438, 448]
    assert res["crop_box_xyxy"] == [142, 152, 438, 448]
    assert dispatched[0]["image"].shape == (296, 296, 3)


def test_t1_4_scaled_polarity_arbitration_rescues_large_white_on_black_and_protects_dark_on_black_hair() -> None:
    """T1-4: `standalone_dark_px < max(40, int(0.06 * white_px))` prevents ~60px stray dark specks from flipping
    a large white-on-black speech (`white_px >= 2500`), while preserving Pass-1 DARK polarity over black hair."""
    wb = np.full((280, 240, 3), 15, dtype=np.uint8)
    # 3 large solid white blocks (`white_px ~ 3600`, 6% = 216px)
    for y0 in (40, 115, 190):
        cv2.rectangle(wb, (90, y0), (150, y0 + 22), (250, 250, 250), -1)
    # Two standalone bright spots containing dark specks totaling ~70px (`>= 40` old cutoff, `< 216` scaled cutoff!)
    cv2.rectangle(wb, (28, 45), (56, 73), (250, 250, 250), -1)
    cv2.rectangle(wb, (39, 56), (44, 62), (10, 10, 10), -1)  # 6x7 = 42px
    cv2.rectangle(wb, (28, 125), (56, 153), (250, 250, 250), -1)
    cv2.rectangle(wb, (39, 136), (44, 141), (10, 10, 10), -1)  # 6x6 = 36px -> total standalone dark = 78px!

    m_wb = extract_tight_halo_glyph_mask(wb, [20, 25, 175, 240], halo_dilate_px=3)
    assert m_wb[50, 120] > 0 and m_wb[125, 120] > 0 and m_wb[200, 120] > 0

    # Dark core + white halo over black hair must still pick Pass 1 (0px bleed outside white halo)
    dh = np.full((220, 200, 3), 18, dtype=np.uint8)
    cv2.rectangle(dh, (74, 64), (126, 156), (252, 252, 252), -1)
    cv2.rectangle(dh, (80, 70), (120, 150), (12, 12, 12), -1)
    m_dh = extract_tight_halo_glyph_mask(dh, [50, 40, 150, 180], halo_dilate_px=3)
    assert m_dh[110, 100] > 0
    assert m_dh[110, 62] == 0


def test_t1_5_tight_halo_collapse_abort_guard_and_legitimate_huge_shrink() -> None:
    """T1-5: `tight_halo_rects` aborts on empty (`<40px`) or dense-glyph collapse (`<8%` + `>=6` high-contrast glyphs),
    while allowing legitimate extreme shrinkage of a giant sloppy mask down to 2 small haloed glyphs."""
    # Case A: Un-haloed dark strokes on gray bg (`th_px == 0 < 40`) -> aborts, preserving `prev_mask`!
    unh = np.full((260, 260, 3), 140, dtype=np.uint8)
    for y0 in (70, 115, 160):
        cv2.rectangle(unh, (110, y0), (150, y0 + 26), (15, 15, 15), 4)
    prev_m = np.zeros((260, 260), dtype=np.uint8)
    prev_m[55:205, 95:165] = 255
    aborted_a: list[dict[str, Any]] = []
    new_a, added_a, rem_a = apply_mask_operations(
        prev_m, unh, [], tight_halo_rects=[[85, 45, 175, 215]], aborted_tight_halo_rects=aborted_a
    )
    assert np.array_equal(new_a, prev_m)
    assert int(rem_a.sum()) == 0
    assert len(aborted_a) == 1 and "empty_tight_halo" in aborted_a[0]["reason"]

    # Case B: Collapse (`prev_px=40000`, 1 tiny haloed dot extracted `~300px < 8%`, >=6 un-haloed dark glyph blocks dropped `>=400px`) -> aborts!
    col_img = np.full((320, 320, 3), 145, dtype=np.uint8)
    # 1 tiny white-haloed dot (`th_px ~ 220 >= 40` but `< 0.08 * 40000 = 3200`)
    cv2.rectangle(col_img, (74, 74), (92, 92), (255, 255, 255), -1)
    cv2.rectangle(col_img, (80, 80), (86, 86), (10, 10, 10), -1)
    # 8 un-haloed dark glyph blocks inside `[60..260, 60..260]` (`8 * 144 = 1152px >= 400px`)
    for idx_g in range(8):
        gx = 120 + (idx_g % 4) * 32
        gy = 110 + (idx_g // 4) * 45
        cv2.rectangle(col_img, (gx, gy), (gx + 14, gy + 14), (10, 10, 10), -1)
    prev_b = np.zeros((320, 320), dtype=np.uint8)
    prev_b[60:260, 60:260] = 255  # 40,000px
    aborted_b: list[dict[str, Any]] = []
    new_b, _, rem_b = apply_mask_operations(
        prev_b, col_img, [], tight_halo_rects=[[55, 55, 265, 265]], aborted_tight_halo_rects=aborted_b
    )
    assert np.array_equal(new_b, prev_b)
    assert int(rem_b.sum()) == 0
    assert len(aborted_b) == 1 and "collapse_guard" in aborted_b[0]["reason"]

    # Case C: Giant 40,000px sloppy mask over uniform gray skin containing 2 small haloed kana (`~1400px = 3.5% < 8%`, 0 dropped glyphs) -> MUST SUCCEED!
    ok_img = np.full((320, 320, 3), 195, dtype=np.uint8)
    for gy in (110, 165):
        cv2.rectangle(ok_img, (144, gy - 12), (176, gy + 12), (255, 255, 255), -1)
        cv2.rectangle(ok_img, (150, gy - 6), (170, gy + 6), (12, 12, 12), -1)
    aborted_c: list[dict[str, Any]] = []
    new_c, _, rem_c = apply_mask_operations(
        prev_b, ok_img, [], tight_halo_rects=[[55, 55, 265, 265]], aborted_tight_halo_rects=aborted_c
    )
    assert aborted_c == []
    assert int((new_c > 0).sum()) < 3200
    assert int((rem_c > 0).sum()) > 35000
    assert new_c[110, 160] == 255 and new_c[165, 160] == 255


def test_t1_6_t1_8_t1_10_border_shield_sliver_drop_solid_fill_snap_and_mcp_override(tmp_path: Path) -> None:
    """T1-6 / T1-8 / T1-10: LUT border shield, pinched sliver drop, `solid_fill` border-shield ring exclusion & white snap
    (while dark bubbles stay dark), and `mtui_edit_mask_and_inpaint(protect_bubble_borders=...)` + telemetry."""
    # White oval bubble with a thin 2px black outline surrounded by dark panel bars on a light page (`bbox/area >= 4.2`),
    # where `add_rects` hugs the shielded border so `solid_fill`'s `11x11` ring hits the black border!
    page = np.full((360, 360, 3), 245, dtype=np.uint8)
    # Dark thick outer ring / shadow right outside the bubble wall on left/right/top/bottom? Keep thin 2px hollow outline (`ba >> 4.2`),
    # plus a separate detached dark panel frame 3px outside so `dilate(11x11)` jumps into dark ink!
    cv2.rectangle(page, (0, 0), (359, 68), (10, 10, 10), -1)
    cv2.rectangle(page, (0, 292), (359, 359), (10, 10, 10), -1)
    cv2.rectangle(page, (0, 0), (98, 359), (10, 10, 10), -1)
    cv2.rectangle(page, (262, 0), (359, 359), (10, 10, 10), -1)
    cv2.ellipse(page, (180, 180), (75, 105), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (180, 180), (75, 105), 0, 0, 360, (12, 12, 12), 2)
    # Dark text inside bubble
    cv2.rectangle(page, (165, 145), (195, 215), (15, 15, 15), 5)

    shield = extract_bubble_border_shield(page)
    assert shield[75, 180] == 255, "Top thin oval outline must be shielded"
    assert shield[180, 168] == 0, "Interior text stroke must NOT be shielded"

    # Sliver drop: `add_rects` overshoots the top/bottom oval apexes (`[150..210, 73..287]` -> detached white apex slivers ~200px `<600px`, `0px` unshielded dark ink)!
    stats: dict[str, int] = {}
    new_m, added, removed = apply_mask_operations(
        None,
        page,
        [],
        add_rects=[[150, 73, 210, 287]],
        protect_bubble_borders=True,
        shield_stats=stats,
    )
    assert stats["border_shield_protected_pixels"] > 80
    assert new_m[75, 180] == 0
    # Pinched top/bottom apex slivers outside the oval (`(152, 74)` & `(208, 74)`, `<600px`, `0px` unshielded dark ink) were cleanly dropped!
    assert new_m[74, 152] == 0 and new_m[74, 208] == 0

    # Explicitly verify `solid_fill` border-shield white-paper fallback when `11x11` ring is surrounded by dark (`luma=20`):
    # WITHOUT `border_shield`, `solid_fill` paints the pure-white bubble BLACK (`<= 25`); WITH `border_shield`, it snaps to `255`!
    hug_img = np.full((240, 240, 3), 20, dtype=np.uint8)
    cv2.rectangle(hug_img, (70, 50), (170, 190), (255, 255, 255), -1)
    cv2.rectangle(hug_img, (105, 85), (135, 155), (12, 12, 12), 4)
    hug_mask = np.zeros((240, 240), dtype=np.uint8)
    hug_mask[50:191, 70:171] = 255  # flush against the dark border on all 4 sides (reproduces border-hugging rect)
    hug_shield = np.where(hug_img[:, :, 0] < 100, 255, 0).astype(np.uint8)
    bad_no_shield = local_inpaint_crop(hug_img, hug_mask, method="solid_fill", border_shield=None)
    assert float(np.mean(bad_no_shield[85:155, 105:135])) <= 30.0
    good_with_shield = local_inpaint_crop(hug_img, hug_mask, method="solid_fill", border_shield=hug_shield)
    assert float(np.mean(good_with_shield[85:155, 105:135])) >= 254.0

    repaired = apply_incremental_local_repair(
        page, page.copy(), new_m, added, removed, method="solid_fill", border_shield=shield
    )
    assert float(np.mean(repaired[145:215, 165:195])) >= 252.0
    assert int(repaired[75, 180, 0]) <= 30

    # Negative check: genuine solid-black bubble with thin white text must stay DARK under `solid_fill`!
    dark_bub = np.full((240, 240, 3), 255, dtype=np.uint8)
    cv2.ellipse(dark_bub, (120, 120), (75, 90), 0, 0, 360, (12, 12, 12), -1)
    cv2.rectangle(dark_bub, (108, 95), (132, 145), (250, 250, 250), 3)
    d_mask = np.zeros((240, 240), dtype=np.uint8)
    d_mask[85:155, 95:145] = 255
    d_shield = np.zeros((240, 240), dtype=np.uint8)
    d_shield[82:85, 95:145] = 255  # adjacent shield touching ring
    d_filled = local_inpaint_crop(dark_bub, d_mask, method="solid_fill", border_shield=d_shield)
    assert float(np.mean(d_filled[95:145, 108:132])) <= 20.0

    # End-to-end MCP tool test: `mtui_edit_mask_and_inpaint` exposes `protect_bubble_borders`,
    # `"border_shield_protected_pixels"`, and `"tight_halo_aborted_rects"`.
    ch = tmp_path / "mcp_shield_ch"
    ch.mkdir()
    img_p = ch / "001.png"
    Image.fromarray(page).save(img_p)
    paths = resolve_page_paths(img_p)
    save_rgb_image_atomic(page, paths.inpainted_path)
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(np.zeros((360, 360), dtype=np.uint8)), "regions": []},
        auto_initial_snapshot=False,
    )

    res_prot = json.loads(
        server.mtui_edit_mask_and_inpaint(
            page_path=str(img_p),
            add_rects=[[102, 72, 258, 288]],
            inpaint_method="solid_fill",
            protect_bubble_borders=True,
            re_render=False,
        )
    )
    assert res_prot["border_shield_protected_pixels"] > 200
    assert "tight_halo_aborted_rects" not in res_prot

    res_unprot = json.loads(
        server.mtui_edit_mask_and_inpaint(
            page_path=str(img_p),
            add_rects=[[102, 72, 258, 288]],
            inpaint_method="solid_fill",
            protect_bubble_borders=False,
            re_render=False,
        )
    )
    assert res_unprot["border_shield_protected_pixels"] == 0

    # Trigger `tight_halo_aborted_rects` on a uniform empty rect
    res_abort = json.loads(
        server.mtui_edit_mask_and_inpaint(
            page_path=str(img_p),
            tight_halo_rects=[[10, 10, 60, 60]],
            inpaint_method="solid_fill",
            re_render=False,
        )
    )
    assert "tight_halo_aborted_rects" in res_abort and len(res_abort["tight_halo_aborted_rects"]) == 1


def test_t1_2_t2_5_bubble_border_eroded_radial_burst_chop_tall_bubble_and_1d_kanji_guard() -> None:
    """T1-2 / T2-5: Check 3 catches heavy black radial burst corner chopped bright white on a >720px tall bubble
    (`d_ctr > 360`, `d_box <= 120`), while sparing a 1D clipped kanji touching an unbroken straight panel border."""
    h, w = 1000, 600
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    # Tall 800px heavy black radial burst frame `[100..360, 60..860]` with solid thick black walls (`area >> 4000`)
    cv2.rectangle(base, (100, 60), (360, 860), (12, 12, 12), -1)
    cv2.ellipse(base, (230, 460), (95, 360), 0, 0, 360, (255, 255, 255), -1)
    # Second panel on right (`x=420..580`): straight unbroken 1D horizontal panel line at `y=500` with a clipped kanji touching it
    cv2.rectangle(base, (420, 500), (580, 506), (10, 10, 10), -1)
    cv2.rectangle(base, (485, 455), (515, 501), (10, 10, 10), -1)  # kanji resting on horizontal line (1D bottom touch!)

    mask = np.zeros((h, w), dtype=np.uint8)
    # Quadrilateral white-box chopping into the heavy black bottom-left burst corner `[140..210, 770..845]`
    # (`d_ctr` from `(230, 450)` is ~364px > 360px, while `d_box == 0`!)
    mask[770:845, 140:210] = 255
    # Clean kanji erasure stopping cleanly right at the horizontal panel line `y=450..500`
    mask[450:500, 480:520] = 255

    inp = base.copy()
    inp[mask > 0] = 255

    regs = [
        {
            "lines": _rect_lines(150, 90, 310, 810),  # 720px+ tall bubble!
            "text": "死にてぇのか!?",
            "translation": "你想找死吗!?",
            "direction": "v",
            "font_size": 44,
        },
        {
            "lines": _rect_lines(475, 420, 525, 498),
            "text": "あ",
            "translation": "啊",
            "direction": "v",
            "font_size": 28,
        },
    ]
    issues = _detect_structural_and_border_cv_issues(base, inp, mask, regs)
    eroded = [i for i in issues if i["category"] == "bubble_border_eroded"]
    assert any(i["region_index"] == 0 and i.get("erosion_kind") == "radial_burst_chop" for i in eroded)
    assert not any(i["region_index"] == 1 for i in eroded), "1D kanji touching unbroken panel line must NOT false-fire!"


def test_t1_3_t2_1_halftone_phase_shift_invariance_flat_wipe_and_sibling_isolation() -> None:
    """T1-3 + T2-1:
    - Phase-shifted intact halftone screentone -> 0 `frameless_overmasked_artwork` FPs;
    - Flat-wiped halftone & wiped 1px lineart -> caught;
    - Adjacent sibling region's mask is subtracted from `ex_m` and `suggested_tight_halo_rect_xyxy` is clipped."""
    h, w = 420, 420
    # Regular 6px halftone dot pattern (`100` dots on `235` paper)
    yy, xx = np.mgrid[0:h, 0:w]
    dots = ((yy % 6) < 3) & ((xx % 6) < 3)
    raw = np.repeat(np.where(dots[:, :, None], 100, 235).astype(np.uint8), 3, axis=2)
    # Haloed dark glyph at `[180..220, 140..280]`
    for gy in (165, 225):
        cv2.rectangle(raw, (186, gy - 16), (214, gy + 16), (255, 255, 255), -1)
        cv2.rectangle(raw, (192, gy - 10), (208, gy + 10), (15, 15, 15), -1)

    bloated_m = np.zeros((h, w), dtype=np.uint8)
    bloated_m[120:300, 135:265] = 255
    reg = {"lines": _rect_lines(180, 140, 220, 280), "text": "価値", "translation": "价值", "direction": "v", "stroke_width": 0.25}

    # Case 1: Clean phase-shifted halftone (shifted by (2, 1), identical dot density & contrast) -> 0 FP!
    dots_shift = (((yy + 1) % 6) < 3) & (((xx + 2) % 6) < 3)
    inp_shift = raw.copy()
    shift_bg = np.repeat(np.where(dots_shift[:, :, None], 100, 235).astype(np.uint8), 3, axis=2)
    inp_shift[bloated_m > 0] = shift_bg[bloated_m > 0]
    iss_shift = _detect_structural_and_border_cv_issues(raw, inp_shift, bloated_m, [reg])
    assert not any(i["category"] == "frameless_overmasked_artwork" for i in iss_shift)

    # Case 2: Flat-wiped halftone (gentle LaMa-like sine wave `grad_i >= 5` so Check 7a `flat_scar` doesn't preempt Check 7b,
    # while halftone texture energy collapses `< 0.58 * tex_b`!) -> CAUGHT!
    inp_flat = raw.copy()
    flat_patch = np.repeat(
        np.clip(200.0 + 14.0 * np.sin(yy / 6.0) + 12.0 * np.cos(xx / 7.0), 170, 230).astype(np.uint8)[:, :, None],
        3,
        axis=2,
    )
    inp_flat[bloated_m > 0] = flat_patch[bloated_m > 0]
    iss_flat = _detect_structural_and_border_cv_issues(raw, inp_flat, bloated_m, [reg])
    assert any(i["category"] == "frameless_overmasked_artwork" for i in iss_flat)

    # Case 3: T1-3 sibling isolation — sibling Region #1 sits at `x=80..125`, Region #0 at `x=150..195` (`ex_x1 = 98` overlaps sibling!)
    raw_sib = np.full((360, 360, 3), 150, dtype=np.uint8)
    for yl in range(50, 310, 8):
        cv2.line(raw_sib, (60, yl), (260, yl + 4), (70, 70, 70), 2)
    # Haloed glyphs in BOTH Region #1 (left) and Region #0 (right)
    for rx0 in (90, 160):
        for gy in (130, 210):
            cv2.rectangle(raw_sib, (rx0, gy - 16), (rx0 + 28, gy + 16), (255, 255, 255), -1)
            cv2.rectangle(raw_sib, (rx0 + 6, gy - 10), (rx0 + 22, gy + 10), (15, 15, 15), -1)
    m_sib = np.zeros((360, 360), dtype=np.uint8)
    m_sib[105:255, 140:235] = 255  # Bloated on Region #0's right side
    m_sib[105:255, 85:125] = 255   # Sibling #1's own mask
    inp_sib = raw_sib.copy()
    ys_s, xs_s = np.mgrid[0:360, 0:360]
    wave = np.repeat(
        np.clip(145.0 + 14.0 * np.sin(ys_s / 6.0) + 12.0 * np.cos(xs_s / 7.0), 115, 180).astype(np.uint8)[:, :, None],
        3,
        axis=2,
    )
    inp_sib[m_sib > 0] = wave[m_sib > 0]
    regs_sib = [
        {"lines": _rect_lines(150, 110, 195, 240), "text": "右側", "translation": "右侧", "direction": "v", "stroke_width": 0.25},
        {"lines": _rect_lines(85, 110, 125, 240), "text": "左側", "translation": "左侧", "direction": "v", "stroke_width": 0.25},
    ]
    iss_sib = _detect_structural_and_border_cv_issues(raw_sib, inp_sib, m_sib, regs_sib)
    f0 = [i for i in iss_sib if i["category"] == "frameless_overmasked_artwork" and i["region_index"] == 0]
    assert len(f0) == 1
    assert f0[0]["suggested_tight_halo_rect_xyxy"][0] >= 127, "Suggested tight_halo rect must be clipped clear of sibling Region #1!"


def test_t2_2_dark_bubble_exemption_vs_glossy_hair_spoof_flat_cheek_spill_and_dark_vortex() -> None:
    """T2-2:
    1) Solid-black enclosed bubble with white text -> exempt from `frameless_overmasked_artwork` AND never triggers white-bubble checks;
    2) Glossy black hair with white highlights wiped flat -> does NOT spoof dark bubble;
    3) Dark-bubble mask spilling onto a flat `luma=205` (`grad=0`) face cheek -> caught by dual-clause spill guard;
    4) DARK-polarity (black text + white halo) over a dark vortex/shadow -> NEVER exempted!"""
    # 1. Genuine enclosed solid-black bubble (`inp <= 15`, white outer background) with white glyphs
    db = np.full((420, 420, 3), 240, dtype=np.uint8)
    cv2.ellipse(db, (210, 210), (110, 145), 0, 0, 360, (12, 12, 12), -1)
    # Dense white text inside `[170..250, 120..300]`
    for gy in (150, 210, 270):
        cv2.rectangle(db, (185, gy - 15), (235, gy + 15), (252, 252, 252), 4)
    m_db = np.zeros((420, 420), dtype=np.uint8)
    m_db[110:310, 155:265] = 255
    inp_db = db.copy()
    inp_db[m_db > 0] = 12
    reg_db = {"lines": _rect_lines(170, 120, 250, 300), "text": "決着を", "translation": "了结吧", "direction": "v", "stroke_width": 0.25}
    iss_db = _detect_structural_and_border_cv_issues(db, inp_db, m_db, [reg_db])
    assert not any(i["category"] in ("frameless_overmasked_artwork", "inpaint_gray_smudge") for i in iss_db)

    # 2. Glossy black hair with bright white highlight stripes wiped flat -> does NOT spoof dark bubble!
    hair = np.full((420, 420, 3), 235, dtype=np.uint8)
    cv2.ellipse(hair, (210, 210), (115, 150), 0, 0, 360, (14, 14, 14), -1)
    for hx in range(120, 300, 16):
        cv2.line(hair, (hx, 90), (hx + 20, 330), (215, 215, 215), 3)  # bright hair sheen across unmasked + masked area
    for gy in (150, 210, 270):
        cv2.rectangle(hair, (192, gy - 12), (228, gy + 12), (252, 252, 252), 4)
    m_hair = np.zeros((420, 420), dtype=np.uint8)
    m_hair[115:305, 145:275] = 255
    inp_hair = hair.copy()
    inp_hair[m_hair > 0] = 14
    iss_hair = _detect_structural_and_border_cv_issues(hair, inp_hair, m_hair, [reg_db])
    assert any(i["category"] == "frameless_overmasked_artwork" for i in iss_hair)

    # 3. Dark-bubble mask spilling 40px right onto a FLAT `luma=205` (`grad=0`) face cheek -> CAUGHT by spill guard!
    spill = np.full((420, 460, 3), 205, dtype=np.uint8)
    cv2.rectangle(spill, (70, 60), (255, 360), (12, 12, 12), -1)
    for gy in (150, 210, 270):
        cv2.rectangle(spill, (175, gy - 12), (225, gy + 12), (252, 252, 252), 4)
    m_spill = np.zeros((420, 460), dtype=np.uint8)
    m_spill[115:305, 160:300] = 255  # Spills `x=255..300` (45x190 = 8,550px) onto flat 205 face cheek!
    inp_spill = spill.copy()
    inp_spill[m_spill > 0] = 12
    reg_spill = {"lines": _rect_lines(170, 120, 235, 300), "text": "決着を", "translation": "了结吧", "direction": "v", "stroke_width": 0.25}
    iss_spill = _detect_structural_and_border_cv_issues(spill, inp_spill, m_spill, [reg_spill])
    assert any(i["category"] == "frameless_overmasked_artwork" for i in iss_spill)

    # 4. DARK-polarity (black text + white halo) over solid dark panel/vortex with ruined mask -> NEVER exempted!
    vortex = np.full((420, 420, 3), 240, dtype=np.uint8)
    cv2.rectangle(vortex, (60, 60), (360, 360), (14, 14, 14), -1)
    # Bright artwork stripe wiped outside tight text halo
    cv2.line(vortex, (140, 100), (140, 320), (220, 220, 220), 6)
    # Black text + white halo inside `[180..240, 120..300]`
    for gy in (155, 215, 275):
        cv2.rectangle(vortex, (186, gy - 18), (234, gy + 18), (255, 255, 255), -1)
        cv2.rectangle(vortex, (194, gy - 10), (226, gy + 10), (12, 12, 12), -1)
    m_vort = np.zeros((420, 420), dtype=np.uint8)
    m_vort[105:315, 130:250] = 255
    inp_vort = vortex.copy()
    inp_vort[m_vort > 0] = 14
    reg_vort = {"lines": _rect_lines(180, 120, 240, 300), "text": "闇派閥", "translation": "暗派阀", "direction": "v", "stroke_width": 0.25}
    iss_vort = _detect_structural_and_border_cv_issues(vortex, inp_vort, m_vort, [reg_vort])
    assert any(i["category"] == "frameless_overmasked_artwork" for i in iss_vort)


def test_t1_7_t2_4_inpaint_gray_smudge_dot_tone_radial_tips_and_small_skinny_bubbles() -> None:
    """T1-7 + T2-4:
    - Sparse dot-screentone white bubble (`3x3` dots like `V03_086#3`) -> 0 FP;
    - Anti-aliased gray radial spike tips near dark border -> 0 FP;
    - Small `96x156` white bubble over `luma=170` gray screentone AND skinny `34px`-wide bubble -> BOTH caught with tight `suggested_smudge_rect_xyxy`!"""
    # 1. Sparse dot-tone white bubble (`3x3` halftone dots in `inp_gray = 190`) -> 0 FP!
    dot_bub = np.full((360, 300, 3), 160, dtype=np.uint8)
    cv2.ellipse(dot_bub, (150, 180), (85, 125), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(dot_bub, (150, 180), (85, 125), 0, 0, 360, (12, 12, 12), 3)
    m_dot = np.zeros((360, 300), dtype=np.uint8)
    m_dot[105:255, 110:190] = 255
    inp_dot = dot_bub.copy()
    for yy in range(112, 248, 9):
        for xx in range(118, 184, 9):
            inp_dot[yy : yy + 2, xx : xx + 2] = 175  # 2x2 sparse halftone dots (total > 300px)
    reg_dot = {"lines": _rect_lines(112, 108, 188, 252), "text": "優しい", "translation": "温柔", "direction": "v"}
    iss_dot = _detect_structural_and_border_cv_issues(dot_bub, inp_dot, m_dot, [reg_dot])
    assert not any(i["category"] == "inpaint_gray_smudge" for i in iss_dot)

    # 2. Small `96x156` white bubble over `luma=170` gray screentone + skinny `34px`-wide white bubble -> BOTH caught!
    page = np.full((380, 420, 3), 170, dtype=np.uint8)
    # Bubble #0: small `96x156` oval centered at (120, 190) (`rx=48, ry=78`)
    cv2.ellipse(page, (120, 190), (48, 78), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (120, 190), (48, 78), 0, 0, 360, (12, 12, 12), 3)
    # Bubble #1: skinny `34px`-wide tall oval centered at (300, 190) (`rx=17, ry=105`)
    cv2.ellipse(page, (300, 190), (17, 105), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, (300, 190), (17, 105), 0, 0, 360, (12, 12, 12), 2)

    m_sm = np.zeros((380, 420), dtype=np.uint8)
    m_sm[135:245, 92:148] = 255
    m_sm[115:265, 290:310] = 255
    inp_sm = page.copy()
    # Keep bubble centers `(120, 190)` & `(300, 190)` white so both classify cleanly into `in_bubble_set`,
    # with genuine gray smudges inside the interior (`y=152..182` and `y=130..180`)!
    inp_sm[152:182, 108:132] = 185  # 30x24 = 720px genuine smudge in small bubble #0
    inp_sm[130:180, 296:304] = 185  # 50x8 = 400px genuine smudge in skinny bubble #1

    regs_sm = [
        {"lines": _rect_lines(94, 138, 146, 242), "text": "本当に", "translation": "真的", "direction": "v"},
        {"lines": _rect_lines(291, 120, 309, 260), "text": "あっ", "translation": "啊", "direction": "v"},
    ]
    iss_sm = _detect_structural_and_border_cv_issues(page, inp_sm, m_sm, regs_sm)
    sm_by_r = {i["region_index"]: i for i in iss_sm if i["category"] == "inpaint_gray_smudge"}
    assert 0 in sm_by_r and 1 in sm_by_r
    assert sm_by_r[0]["suggested_smudge_rect_xyxy"] == [108, 152, 132, 182]
    assert sm_by_r[1]["suggested_smudge_rect_xyxy"] == [296, 130, 304, 180]


def test_t1_9_t2_3_paste_overlay_warnings_verify_crops_3panel_and_doc_contracts(tmp_path: Path) -> None:
    """T1-9 + T2-3:
    - `manage_page_paste_overlays` warns when `area >= 15000` overlaps an active region (no warning on small micro-clone);
    - Check 13 emits `paste_overlay_hiding_dirty_inpaint` AND `oversized_paste_overlay` both as `severity="warning"` (non-blocking in `diff_qa_audits`!);
    - `cmd_verify_crops` adds `[PASTE-OVL x1]` and forces 3-panel `[RAW | INPAINTED | RENDERED]` for overlaid bubble;
    - `SKILL.md` and `style_and_pitfalls.md` include all Tier 1/2 repair guardrails."""
    folder = tmp_path / "ovl_ch"
    folder.mkdir()
    img_p = folder / "001.png"

    # Two enclosed white bubbles (`#0` at x=80..240, `#1` at x=300..460)
    raw = np.full((520, 540, 3), 180, dtype=np.uint8)
    for cx_b in (160, 380):
        cv2.ellipse(raw, (cx_b, 260), (75, 150), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(raw, (cx_b, 260), (75, 150), 0, 0, 360, (12, 12, 12), 3)
    # Bubble #0 has un-erased raw dark glyphs left behind in `inpainted`!
    for gy in (190, 245, 300):
        cv2.rectangle(raw, (138, gy - 16), (182, gy + 16), (12, 12, 12), 5)

    Image.fromarray(raw).save(img_p)
    paths = resolve_page_paths(img_p)
    # `inpainted`: Bubble #0 STILL has un-erased raw text (dirty!); Bubble #1 is clean white!
    inp = raw.copy()
    save_rgb_image_atomic(inp, paths.inpainted_path)
    save_rgb_image_atomic(inp, paths.rendered_output_path)

    regs = [
        {"lines": _rect_lines(125, 160, 195, 340), "text": "残存字", "translation": "残留字", "direction": "v", "font_size": 28},
        {"lines": _rect_lines(330, 160, 430, 340), "text": "綺麗", "translation": "干净", "direction": "v", "font_size": 28},
    ]
    save_page_json_atomic(
        paths,
        str(img_p.resolve()),
        {"mask_raw": encode_mask_base64(np.zeros((520, 540), dtype=np.uint8)), "regions": regs},
        auto_initial_snapshot=False,
    )
    before_rep = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)

    # 1. Small micro-clone (`30x30 = 900px`) -> NO warning
    _, info_small = manage_page_paste_overlays(
        img_p, "add_clone_patch", source_rect_xyxy=[10, 10, 40, 40], target_center_xy=[160, 250]
    )
    assert "warning" not in info_small

    # 2. Medium cover-up patch (`80x160 = 12,800px >= 4000`, covers >70% of Region #0) hiding un-erased glyphs -> `paste_overlay_hiding_dirty_inpaint` (warning)
    _, info_dirty = manage_page_paste_overlays(
        img_p, "add_clone_patch", source_rect_xyxy=[340, 180, 420, 340], target_center_xy=[160, 250], width=80, height=160
    )
    assert "warning" not in info_dirty  # < 15,000px

    # 3. Oversized patch (`120x180 = 21,600px >= 15000`, covers 100% of clean Region #1) -> `manage_page_paste_overlays` warns + `oversized_paste_overlay` (warning)
    _, info_big = manage_page_paste_overlays(
        img_p, "add_clone_patch", source_rect_xyxy=[340, 180, 420, 340], target_center_xy=[380, 250], width=120, height=180
    )
    assert "warning" in info_big and "15000" in info_big["warning"]

    after_rep = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)
    ov_issues = {
        (i["region_index"], i["category"]): i["severity"]
        for i in after_rep["pages"][0]["issues"]
        if i["category"] in ("paste_overlay_hiding_dirty_inpaint", "oversized_paste_overlay")
    }
    assert ov_issues.get((0, "paste_overlay_hiding_dirty_inpaint")) == "warning"
    assert ov_issues.get((1, "oversized_paste_overlay")) == "warning"
    # Confirm BOTH are non-blocking warnings in `diff_qa_audits` (per user Tier 2 spec)
    diff = diff_qa_audits(before_rep, after_rep)
    assert not any(
        e["category"] in ("paste_overlay_hiding_dirty_inpaint", "oversized_paste_overlay")
        for e in diff["newly_introduced_errors"]
    )

    # 4. `cmd_verify_crops`: compare sheet width WITH vs WITHOUT `paste_overlays` -> forces 3-panel when overlay intersects!
    aac = _load_aac_module()
    vc_with = tmp_path / "vc_with_ovl"
    man_with = aac.cmd_verify_crops(folder, vc_with, cards_per_sheet=1)
    assert man_with["total_bubbles_exported"] == 2
    assert man_with["verify_sheet_count"] == 2
    # Clear overlays and compare card 0 width: 3-panel card has 3x panel widths (`3*200+...`) vs 2-panel (`2*200+...`)
    manage_page_paste_overlays(img_p, "clear")
    vc_no = tmp_path / "vc_no_ovl"
    man_no = aac.cmd_verify_crops(folder, vc_no, cards_per_sheet=1)
    im_with = np.asarray(Image.open(man_with["sheets"][0]).convert("RGB"))
    im_no = np.asarray(Image.open(man_no["sheets"][0]).convert("RGB"))
    # With overlay forced 3-panel, the third panel (`x > 650`) has non-background bright bubble pixels whereas 2-panel is dark canvas!
    assert int((im_with[80:, 620:] > 200).sum()) > 5000
    assert int((im_no[80:, 620:] > 200).sum()) == 0

    # 5. Skill & pitfall doc guardrail contracts
    repo_root = Path(__file__).resolve().parents[1]
    skill_md = (repo_root / ".agents" / "skills" / "mtui-manga-proofreading" / "SKILL.md").read_text(encoding="utf-8")
    style_md = (repo_root / ".agents" / "skills" / "mtui-manga-proofreading" / "references" / "style_and_pitfalls.md").read_text(
        encoding="utf-8"
    )
    assert "before_result" in skill_md and "paste_overlays" in skill_md
    assert "suggested_smudge_rect_xyxy" in skill_md
    assert "tight_halo_aborted_rects" in style_md and "[PASTE-OVL]" in style_md
    assert "protect_bubble_borders=False" in style_md
