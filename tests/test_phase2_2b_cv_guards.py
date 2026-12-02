"""Phase 2 (Narrowed Bucket `2-B`) adversarial unit tests for `bubble_centering.py` and `local_inpaint.py`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

import mtui_mcp.bubble_centering as bc
from mtui_mcp.bubble_centering import partition_page_white_bubbles, run_closed_loop_bubble_centering
from mtui_mcp.local_inpaint import (
    detect_inward_bubble_cusps,
    extract_tight_halo_glyph_mask,
    pair_divided_by_bubble_cusps,
)
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import (
    encode_mask_base64,
    load_page_json,
    save_page_json_atomic,
    save_rgb_image_atomic,
)
from mtui_mcp.qa_auditor import run_qa_audit


def _save_test_page(
    chapter: Path,
    name: str,
    raw_rgb: np.ndarray,
    inp_rgb: np.ndarray,
    regions: list[dict[str, Any]],
    res_rgb: np.ndarray | None = None,
    mask_u8: np.ndarray | None = None,
) -> Path:
    chapter.mkdir(parents=True, exist_ok=True)
    img_path = chapter / name
    Image.fromarray(raw_rgb).save(img_path)
    paths = resolve_page_paths(img_path)
    save_rgb_image_atomic(inp_rgb, paths.inpainted_path)
    if res_rgb is not None:
        assert paths.rendered_output_path is not None
        save_rgb_image_atomic(res_rgb, paths.rendered_output_path)
    payload: dict[str, Any] = {"regions": regions}
    if mask_u8 is not None:
        payload["mask_raw"] = encode_mask_base64(mask_u8)
    save_page_json_atomic(paths, str(img_path.resolve()), payload, auto_initial_snapshot=False)
    return img_path


def test_adaptive_stroke_width_preserves_020_chapters_and_skips_frameless() -> None:
    pg = np.full((600, 500), 255, dtype=np.uint8)
    cv2.ellipse(pg, (150, 300), (75, 110), 0, 0, 360, 250, -1)
    cv2.ellipse(pg, (150, 300), (75, 110), 0, 0, 360, 25, 2)
    cv2.ellipse(pg, (360, 300), (75, 110), 0, 0, 360, 250, -1)
    cv2.ellipse(pg, (360, 300), (75, 110), 0, 0, 360, 25, 2)

    # 1. Standard chapter (`stroke_width=0.07` / `0.15`): `0.25` frameless text over dark-bordered chibi face is skipped!
    lobes_std = partition_page_white_bubbles(
        pg,
        [
            {"center": [150.0, 300.0], "direction": "v", "stroke_width": 0.07},
            {"center": [360.0, 300.0], "direction": "v", "stroke_width": 0.25},
        ],
    )
    assert 0 in lobes_std and 1 not in lobes_std

    # 2. `TextBlock(default_stroke_width=0.20)` / `stroke_width: None` chapter: `0.20` bubbles are 100% preserved while `0.25` frameless is skipped!
    lobes_020 = partition_page_white_bubbles(
        pg,
        [
            {"center": [150.0, 300.0], "direction": "v", "stroke_width": None, "default_stroke_width": 0.20},
            {"center": [360.0, 300.0], "direction": "v", "stroke_width": 0.25},
        ],
    )
    assert 0 in lobes_020 and 1 not in lobes_020

    # 3. Single-region `[0.25]` frameless splash page MUST still skip `0.25` (`sw_frameless_cut == 0.22`)!
    lobes_splash = partition_page_white_bubbles(
        pg,
        [{"center": [360.0, 300.0], "direction": "v", "stroke_width": 0.25}],
    )
    assert lobes_splash == {}


def test_perimeter_border_enclosure_accepts_thin_clipped_dashed_cloud_and_interior_icons_rejects_sky_hair() -> None:
    reg = [{"center": [250.0, 300.0], "direction": "v", "stroke_width": 0.07}]

    # 1. 1px-thin pen border on pure-white 255 panel WITH a >800px (`1256px`) interior dark icon (`💢`/`♥`) -> ACCEPTED!
    thin1 = np.full((600, 500), 255, dtype=np.uint8)
    cv2.ellipse(thin1, (250, 300), (90, 130), 0, 0, 360, 250, -1)
    cv2.ellipse(thin1, (250, 300), (90, 130), 0, 0, 360, 80, 1)
    cv2.circle(thin1, (210, 220), 20, 20, -1)  # 1,256px interior dark symbol (`2-C` NOT rejected!)
    assert 0 in partition_page_white_bubbles(thin1, reg)

    # 2. 2-edge corner-clipped bubble (`top y=0` + `right x=499`) on pure-white 255 panel -> ACCEPTED!
    corner = np.full((600, 500), 255, dtype=np.uint8)
    cv2.ellipse(corner, (430, 60), (120, 140), 0, 0, 360, 250, -1)
    cv2.ellipse(corner, (430, 60), (120, 140), 0, 0, 360, 30, 2)
    assert 0 in partition_page_white_bubbles(corner, [{"center": [430.0, 60.0], "direction": "v", "stroke_width": 0.07}])

    # 3. 50%-dashed telepathy/whisper bubble -> ACCEPTED!
    dashed = np.full((600, 500), 210, dtype=np.uint8)
    cv2.ellipse(dashed, (250, 300), (90, 130), 0, 0, 360, 250, -1)
    for ang in range(0, 360, 16):
        cv2.ellipse(dashed, (250, 300), (90, 130), 0, ang, ang + 7, 30, 2)
    assert 0 in partition_page_white_bubbles(dashed, reg)

    # 4. Scalloped cloud bubble -> ACCEPTED!
    cloud = np.full((600, 500), 200, dtype=np.uint8)
    cv2.ellipse(cloud, (250, 300), (85, 120), 0, 0, 360, 250, -1)
    for ang in range(0, 360, 30):
        rad = math.radians(ang)
        bx, by = int(250 + 80 * math.cos(rad)), int(300 + 115 * math.sin(rad))
        cv2.circle(cloud, (bx, by), 26, 250, -1)
        cv2.circle(cloud, (bx, by), 26, 30, 2)
    cv2.ellipse(cloud, (250, 300), (82, 117), 0, 0, 360, 250, -1)
    assert 0 in partition_page_white_bubbles(cloud, reg)

    # 5. Borderless white sky patch & open white hair (only 120 deg arc outlined) -> REJECTED!
    sky = np.full((600, 500), 210, dtype=np.uint8)
    cv2.ellipse(sky, (250, 300), (110, 140), 0, 0, 360, 250, -1)
    assert partition_page_white_bubbles(sky, reg) == {}

    hair = np.full((600, 500), 205, dtype=np.uint8)
    cv2.ellipse(hair, (250, 300), (110, 140), 0, 0, 360, 250, -1)
    cv2.ellipse(hair, (250, 300), (110, 140), 0, 210, 330, 25, 2)
    assert partition_page_white_bubbles(hair, reg) == {}


def test_high_res_4000px_200px_shift_allowed_and_rogue_shift_aborts_to_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. High-res `3000x4000` page: `560x800` bubble at `(1500, 1200)` with `"啊！"` `200px` off-center at `(1700, 1200)`!
    hr_ch = tmp_path / "hires_ch"
    hr_inp = np.full((4000, 3000, 3), 180, dtype=np.uint8)
    cv2.ellipse(hr_inp, (1500, 1200), (280, 400), 0, 0, 360, (20, 20, 20), -1)
    cv2.ellipse(hr_inp, (1500, 1200), (274, 394), 0, 0, 360, (252, 252, 252), -1)
    hr_reg = [
        {
            "lines": [[[1660.0, 1100.0], [1740.0, 1100.0], [1740.0, 1300.0], [1660.0, 1300.0]]],
            "center": [1700.0, 1200.0],
            "text": "あっ！",
            "translation": "啊！",
            "direction": "v",
            "font_size": 56,
        }
    ]
    p_hr = _save_test_page(hr_ch, "001.png", hr_inp, hr_inp, hr_reg)
    rep_hr = run_closed_loop_bubble_centering(hr_ch, passes=1)
    new_cx = rep_hr["001.png"][0]["optical_center"][0]
    # Shift of ~200px (`> 135px`!) MUST succeed without aborting!
    assert (1700.0 - new_cx) >= 180.0
    assert load_page_json(resolve_page_paths(p_hr))[1]["regions"][0]["center"][0] == new_cx

    # 2. Rogue shift exceeding `max(95.0, 0.52 * lobe_bw)` MUST ABORT (`0px` move), NEVER clamp!
    rogue_ch = tmp_path / "rogue_ch"
    rg_inp = np.full((600, 500, 3), 180, dtype=np.uint8)
    cv2.ellipse(rg_inp, (250, 300), (80, 110), 0, 0, 360, (20, 20, 20), -1)
    cv2.ellipse(rg_inp, (250, 300), (76, 106), 0, 0, 360, (252, 252, 252), -1)
    p_rg = _save_test_page(
        rogue_ch,
        "001.png",
        rg_inp,
        rg_inp,
        [
            {
                "lines": [[[230.0, 250.0], [270.0, 250.0], [270.0, 350.0], [230.0, 350.0]]],
                "center": [250.0, 300.0],
                "text": "えっ",
                "translation": "咦",
                "direction": "v",
                "font_size": 26,
            }
        ],
    )
    monkeypatch.setattr(bc, "_estimate_empty_lobe_center", lambda *a, **kw: (395.0, 300.0))
    rep_rg = run_closed_loop_bubble_centering(rogue_ch, passes=1)
    assert rep_rg["001.png"][0]["aborted_shift_guard"] is True
    assert rep_rg["001.png"][0]["optical_center"] == [250.0, 300.0]
    assert load_page_json(resolve_page_paths(p_rg))[1]["regions"][0]["center"] == [250.0, 300.0]


def test_diagonal_cusps_detect_staircase_while_ignoring_1chamber_tail_and_cloud() -> None:
    # 1. Genuine diagonal 2-chamber staircase bubble (`dx=60 >= 45`, `dy=150 >= 45`) -> True!
    stair = np.zeros((420, 360), dtype=np.uint8)
    cv2.ellipse(stair, (210, 130), (75, 95), 0, 0, 360, 255, -1)
    cv2.ellipse(stair, (150, 280), (75, 95), 0, 0, 360, 255, -1)
    assert pair_divided_by_bubble_cusps(detect_inward_bubble_cusps(stair), (210.0, 130.0), (150.0, 280.0)) is True

    # 2. 1-chamber oval with 90° horizontal side pointer tail (`depth=24.5 >= 20`) & staggered split columns (`dx=65, dy=95`) -> False!
    tail90 = np.zeros((420, 380), dtype=np.uint8)
    cv2.ellipse(tail90, (195, 200), (85, 120), 0, 0, 360, 255, -1)
    cv2.fillPoly(tail90, [np.array([[115, 195], [40, 195], [115, 222]], dtype=np.int32)], 255)
    assert pair_divided_by_bubble_cusps(detect_inward_bubble_cusps(tail90), (225.0, 145.0), (160.0, 240.0)) is False

    # 3. 1-chamber scalloped cloud bubble with staggered split columns (`dx=65, dy=95`) -> False!
    cloud = np.zeros((420, 380), dtype=np.uint8)
    cv2.ellipse(cloud, (195, 200), (75, 105), 0, 0, 360, 255, -1)
    for ang in range(0, 360, 36):
        rad = math.radians(ang)
        cv2.circle(cloud, (int(195 + 75 * math.cos(rad)), int(200 + 105 * math.sin(rad))), 34, 255, -1)
    assert pair_divided_by_bubble_cusps(detect_inward_bubble_cusps(cloud), (225.0, 145.0), (160.0, 240.0)) is False


def test_pass2_catchlight_filter_protects_eye_highlights_while_rescuing_small_white_kana_and_hollow_glyphs(
    tmp_path: Path,
) -> None:
    # 1. Character eye looking right (dark iris touching black eyelid against gray skin `luma=195`, white catchlight at `(146, 143)`)
    #    clipped by frameless bbox `[132, 75, 265, 200]` containing small white-on-black katakana `オ/ソ` (`16x17`, `area=272 < 550`)!
    canvas = np.full((300, 360, 3), 195, dtype=np.uint8)
    canvas[:, 180:] = 18
    cv2.ellipse(canvas, (122, 150), (42, 22), 0, 0, 360, (248, 248, 248), -1)
    cv2.ellipse(canvas, (122, 150), (42, 22), 0, 0, 360, (12, 12, 12), 4)
    cv2.circle(canvas, (140, 150), 21, (22, 22, 22), -1)
    cv2.circle(canvas, (146, 143), 5, (255, 255, 255), -1)  # white catchlight `眼神高光`!
    cv2.rectangle(canvas, (220, 90), (235, 106), (250, 250, 250), -1)   # small white katakana `オ`
    cv2.rectangle(canvas, (220, 130), (236, 146), (250, 250, 250), -1)  # small white katakana `ソ`

    m_eye = extract_tight_halo_glyph_mask(canvas, [132, 75, 265, 200], halo_dilate_px=3)
    assert m_eye[143, 146] == 0, "Anime eye catchlight (`眼神高光`) was wrongly masked!"
    assert m_eye[98, 227] > 0 and m_eye[138, 227] > 0, "Small white-on-black katakana `オ/ソ` was deleted!"

    # Also verify `qa_auditor` Check 7b emits ZERO false `frameless_overmasked_artwork` errors on clean manual mask over `オ/ソ`!
    wb_ch = tmp_path / "wb_qa_ch"
    clean_m = np.zeros((300, 360), dtype=np.uint8)
    clean_m[86:110, 216:240] = 255
    clean_m[126:150, 216:240] = 255
    inp = canvas.copy()
    inp[:, 180:] = 18
    _save_test_page(
        wb_ch,
        "001.png",
        canvas,
        inp,
        [
            {
                "lines": [[[212.0, 82.0], [244.0, 82.0], [244.0, 156.0], [212.0, 156.0]]],
                "text": "オソ",
                "translation": "唔嗦",
                "direction": "v",
                "font_size": 24,
                "stroke_width": 0.25,
                "fg_colors": [255, 255, 255],
                "bg_colors": [0, 0, 0],
            }
        ],
        res_rgb=inp,
        mask_u8=clean_m,
    )
    audit = run_qa_audit(wb_ch, check_inpaint_cv=True, check_font_glyphs=False)
    err_cats = {i["category"] for i in audit["pages"][0]["issues"] if i["severity"] == "error"}
    assert "frameless_overmasked_artwork" not in err_cats

    # 2. Hollow white-core + `4px` black-stroke `"あっ"` on gray skin (`195`) AND pure white (`255`) -> 100% masked!
    for bg_v in (195, 255):
        hol = np.full((200, 200, 3), bg_v, dtype=np.uint8)
        cv2.rectangle(hol, (70, 60), (98, 88), (15, 15, 15), -1)
        cv2.rectangle(hol, (75, 65), (93, 83), (252, 252, 252), -1)
        cv2.rectangle(hol, (70, 86), (94, 110), (15, 15, 15), -1)
        cv2.rectangle(hol, (75, 91), (89, 105), (252, 252, 252), -1)
        m_hol = extract_tight_halo_glyph_mask(hol, [55, 45, 115, 125], halo_dilate_px=3)
        assert m_hol[74, 84] > 0 and m_hol[98, 82] > 0
