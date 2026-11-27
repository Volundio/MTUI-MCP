"""Regression tests for all 8 real-world root causes discovered on Sword-Oratoria V15 (`图1` ~ `图8`)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mtui_mcp.font_catalog import check_missing_glyphs, check_region_missing_glyphs
from mtui_mcp.font_detector import classify_current_mtui_font
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import (
    apply_region_updates_to_page,
    encode_mask_base64,
    load_page_json,
    save_page_json_atomic,
    save_rgb_image_atomic,
)
from mtui_mcp.qa_auditor import audit_single_page, run_qa_audit
from mtui_mcp.richtext_builder import sync_region_text_update


def test_fig2_zero_contour_glyph_detection_and_auto_inline_fallback(tmp_path: Path) -> None:
    """图2 (`V15_006 #3`): `文鼎古印体.ttf` (`Arphic Tankuin Bold GB`) maps `﹁﹂︻︼︴` to 0-contour empty slots."""
    missing = check_missing_glyphs("Arphic Tankuin Bold GB", "距离﹁作品﹂完成")
    assert "﹁" in missing and "﹂" in missing
    assert "作" not in missing

    # Raw un-healed region on disk must trigger `missing_font_glyphs`
    raw_reg = {
        "font_family": "Arphic Tankuin Bold GB",
        "translation": "距离﹁作品﹂完成[BR]还差得远︙",
        "direction": "v",
    }
    assert set(check_region_missing_glyphs(raw_reg)) == {"﹁", "﹂"}

    # Saving via `save_page_json_atomic` / `apply_region_updates_to_page` auto-heals punctuation via inline `fontFamily`!
    folder = tmp_path / "guyin_ch"
    folder.mkdir(parents=True)
    img_path = folder / "006.png"
    Image.fromarray(np.full((400, 300, 3), 255, dtype=np.uint8)).save(img_path)
    paths = resolve_page_paths(img_path)
    save_page_json_atomic(
        paths,
        str(img_path.resolve()),
        {
            "regions": [
                {
                    "lines": [[[80.0, 50.0], [180.0, 50.0], [180.0, 300.0], [80.0, 300.0]]],
                    "text": "『作品』の完成には未だ…",
                    "translation": "距离「作品」完成[BR]还差得远…",
                    "font_family": "Arphic Tankuin Bold GB",
                    "font_size": 28,
                    "direction": "v",
                }
            ]
        },
        auto_initial_snapshot=False,
    )
    _, saved = load_page_json(resolve_page_paths(img_path))
    saved_reg = saved["regions"][0]
    assert check_region_missing_glyphs(saved_reg) == []
    inlines_0 = saved_reg["translation_rich"]["blocks"][0]["inlines"]
    fb_runs = [inl for inl in inlines_0 if (inl.get("style") or {}).get("fontFamily")]
    assert len(fb_runs) == 2
    assert {r["text"] for r in fb_runs} == {"﹁", "﹂"}


def test_fig8_prevent_and_detect_double_rotated_vertical_wave_dash(tmp_path: Path) -> None:
    """图8 (`V15_010 #4`): `～` with `rotation: -90` updated to `︴` must NOT retain `rotation: -90`."""
    reg = {
        "direction": "v",
        "font_family": "FZZhunYuan-M02",
        "translation": "哈啊～[BR]那么一瞬间",
        "translation_rich": {
            "format": "richtext.v1",
            "blocks": [
                {
                    "type": "paragraph",
                    "inlines": [
                        {"type": "text", "text": "哈啊", "style": {}},
                        {"type": "text", "text": "～", "style": {"transform": {"rotation": -90.0}}},
                    ],
                },
                {"type": "paragraph", "inlines": [{"type": "text", "text": "那么一瞬间", "style": {}}]},
            ],
        },
    }
    sync_region_text_update(reg, "哈啊︴\n那么一瞬间")
    assert '"rotation"' not in json.dumps(reg.get("translation_rich") or {}, ensure_ascii=False)

    # Also verify `qa_auditor` catches an already-corrupted JSON on disk with `double_rotated_vertical_symbol`!
    folder = tmp_path / "dbl_rot_ch"
    folder.mkdir(parents=True)
    img_path = folder / "010.png"
    Image.fromarray(np.full((400, 300, 3), 255, dtype=np.uint8)).save(img_path)
    paths = resolve_page_paths(img_path)
    paths.json_path.parent.mkdir(parents=True, exist_ok=True)
    corrupted_payload = {
        str(img_path.resolve()): {
            "regions": [
                {
                    "lines": [[[80.0, 50.0], [180.0, 50.0], [180.0, 300.0], [80.0, 300.0]]],
                    "text": "はあ～",
                    "translation": "哈啊︴",
                    "direction": "v",
                    "translation_rich": {
                        "format": "richtext.v1",
                        "blocks": [
                            {
                                "type": "paragraph",
                                "inlines": [
                                    {"type": "text", "text": "哈啊", "style": {}},
                                    {"type": "text", "text": "︴", "style": {"transform": {"rotation": -90.0}}},
                                ],
                            }
                        ],
                    },
                }
            ]
        }
    }
    paths.json_path.write_text(json.dumps(corrupted_payload, ensure_ascii=False), encoding="utf-8")
    rep = audit_single_page(resolve_page_paths(img_path), check_inpaint_cv=False, check_font_glyphs=False)
    cats = {i["category"] for i in rep["issues"]}
    assert "double_rotated_vertical_symbol" in cats


def test_fig3_fig5_yuzumarker_bold_mismatch_and_regular_suffix_strip(tmp_path: Path) -> None:
    """图3 & 图5 (`V15_010 #0,#1`, `V15_014 #5,#6`): `FZHei-B01::Regular` + `Kakumin-Bold` / `ShinGo-Bold` must flag bold mismatch and strip `::Regular` when bolded."""
    assert classify_current_mtui_font("FZHei-B01::Regular") == "ANTIQUE"

    folder = tmp_path / "bold_ym_ch"
    folder.mkdir(parents=True)
    img_path = folder / "010.png"
    page = np.full((500, 400, 3), 255, dtype=np.uint8)
    Image.fromarray(page).save(img_path)
    paths = resolve_page_paths(img_path)
    save_rgb_image_atomic(page, paths.inpainted_path)
    save_page_json_atomic(
        paths,
        str(img_path.resolve()),
        {
            "regions": [
                {
                    "lines": [[[60.0, 60.0], [160.0, 60.0], [160.0, 260.0], [60.0, 260.0]]],
                    "text": "仮面の人物…間違いない",
                    "translation": "戴面具的那家伙︙[BR]绝对不会有错",
                    "font_family": "FZHei-B01::Regular",
                    "font_size": 26,
                    "direction": "v",
                },
                {
                    "lines": [[[200.0, 60.0], [300.0, 60.0], [300.0, 260.0], [200.0, 260.0]]],
                    "text": "私も一緒に行く",
                    "translation": "我要[BR]一起去",
                    "font_family": "FZHei-B01::Regular",
                    "font_size": 30,
                    "direction": "v",
                },
            ]
        },
        auto_initial_snapshot=False,
    )
    ym_cache = {
        "by_ridx": {
            "0": {
                "pred_family": "KAKU_GOTHIC",
                "pred_conf": 0.98,
                "bold_prob": 0.96,
                "heavy_prob": 0.0,
                "family_probs": {"KAKU_GOTHIC": 0.98},
                "top_fonts": [{"font": "A-OTF-KakuminPro-Bold.otf", "prob": 0.96}],
            },
            "1": {
                "pred_family": "KAKU_GOTHIC",
                "pred_conf": 1.0,
                "bold_prob": 1.0,
                "heavy_prob": 0.0,
                "family_probs": {"KAKU_GOTHIC": 1.0},
                "top_fonts": [{"font": "A-OTF-ShinGoPr6-Bold.otf", "prob": 0.52}],
            },
        }
    }
    rep = audit_single_page(resolve_page_paths(img_path), check_inpaint_cv=True, check_font_glyphs=False, yuzumarker_page_cache=ym_cache)
    bold_issues = [i for i in rep["issues"] if i["category"] == "yuzumarker_bold_mismatch"]
    assert {i["region_index"] for i in bold_issues} == {0, 1}

    # Applying bold=True strips `::Regular` and clears `yuzumarker_bold_mismatch`!
    apply_region_updates_to_page(
        img_path,
        [
            {"region_index": 0, "bold": True},
            {"region_index": 1, "font_family": "Source Han Sans SC::Bold", "bold": False},
        ],
    )
    _, fixed_data = load_page_json(resolve_page_paths(img_path))
    assert fixed_data["regions"][0]["font_family"] == "FZHei-B01"
    rep_after = audit_single_page(
        resolve_page_paths(img_path), check_inpaint_cv=True, check_font_glyphs=False, yuzumarker_page_cache=ym_cache
    )
    assert not [i for i in rep_after["issues"] if i["category"] == "yuzumarker_bold_mismatch"]


def test_fig1_fig4_fig6_fig7_toc_header_overflow_and_underfilled_bubble(tmp_path: Path) -> None:
    """图1 (TOC), 图4 (running header), 图6 (fs=119 overflow), 图7 (under-filled bubble & dangling cross-lobe break)."""
    folder = tmp_path / "layout_ch"
    folder.mkdir(parents=True)

    # Page 1: TOC page (`图1`) with centered merged block duplicating `CONTENTS` + un-erased `003` on colored background
    p_toc = folder / "004.png"
    toc_raw = np.full((1000, 750, 3), (212, 218, 232), dtype=np.uint8)
    # Row at y=460..495: left side masked, right side `003` left un-erased!
    toc_raw[465:490, 140:320] = (35, 70, 95)
    cv2.rectangle(toc_raw, (540, 466), (554, 488), (30, 65, 90), 3)
    cv2.rectangle(toc_raw, (560, 466), (574, 488), (30, 65, 90), 3)
    cv2.rectangle(toc_raw, (580, 466), (594, 488), (30, 65, 90), 3)
    Image.fromarray(toc_raw).save(p_toc)
    toc_paths = resolve_page_paths(p_toc)
    toc_mask = np.zeros((1000, 750), dtype=np.uint8)
    toc_mask[460:495, 135:330] = 255
    toc_inp = toc_raw.copy()
    toc_inp[460:495, 135:330] = (212, 218, 232)
    save_rgb_image_atomic(toc_inp, toc_paths.inpainted_path)
    save_page_json_atomic(
        toc_paths,
        str(p_toc.resolve()),
        {
            "mask_raw": encode_mask_base64(toc_mask),
            "regions": [
                {
                    "lines": [[[140.0, 455.0], [520.0, 455.0], [520.0, 680.0], [140.0, 680.0]]],
                    "text": "quest61.<敵地>...003",
                    "translation": "CONTENTS[BR]quest61.〈敌地〉 …003[BR]quest62.〈致命〉 …033",
                    "direction": "h",
                    "alignment": "center",
                    "font_size": 22,
                }
            ],
        },
        auto_initial_snapshot=False,
    )

    # Page 2: Running header (`图4`) + Giant shout-bubble overflow (`图6`) + Stepped 2-lobe under-filled bubble (`图7`)
    p_main = folder / "017.png"
    main_raw = np.full((1200, 900, 3), 170, dtype=np.uint8)
    # Top white margin for running book title (`y=20..75`)
    main_raw[0:95, :] = 255
    main_raw[40:68, 80:320] = 20
    # Shout bubble #1 at x=620..820, y=130..440 (`bw=200, bh=310`)
    cv2.ellipse(main_raw, (720, 285), (95, 150), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(main_raw, (720, 285), (95, 150), 0, 0, 360, (10, 10, 10), 4)
    # Connected stepped 2-lobe bubble at x=120..480, y=520..1080
    cv2.ellipse(main_raw, (365, 675), (105, 145), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(main_raw, (235, 900), (115, 165), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(main_raw, (365, 675), (105, 145), 0, 0, 360, (10, 10, 10), 4)
    cv2.ellipse(main_raw, (235, 900), (115, 165), 0, 0, 360, (10, 10, 10), 4)
    # Re-open waist between the two connected lobes
    cv2.circle(main_raw, (300, 785), 42, (255, 255, 255), -1)
    Image.fromarray(main_raw).save(p_main)

    main_paths = resolve_page_paths(p_main)
    main_inp = main_raw.copy()
    main_inp[38:70, 75:325] = 255
    save_rgb_image_atomic(main_inp, main_paths.inpainted_path)
    save_page_json_atomic(
        main_paths,
        str(p_main.resolve()),
        {
            "regions": [
                {
                    "lines": [[[80.0, 40.0], [320.0, 40.0], [320.0, 68.0], [80.0, 68.0]]],
                    "text": "ソード・オラトリア 15",
                    "translation": "剑姬神圣谭 15",
                    "direction": "h",
                    "font_size": 20,
                },
                {
                    "lines": [[[650.0, 150.0], [790.0, 150.0], [790.0, 420.0], [650.0, 420.0]]],
                    "text": "って どわぁ!?",
                    "translation": "等││[BR]哇啊!?",
                    "direction": "v",
                    "font_size": 119,
                },
                {
                    "lines": [[[310.0, 565.0], [420.0, 565.0], [420.0, 785.0], [310.0, 785.0]]],
                    "text": "城塞ってのは敵の進行に備えて",
                    "translation": "虽说城塞这种地方[BR]为了防备敌人的进攻[BR]往往…",
                    "direction": "v",
                    "font_size": 20,
                },
                {
                    "lines": [[[175.0, 775.0], [295.0, 775.0], [295.0, 1025.0], [175.0, 1025.0]]],
                    "text": "得てして容易には進めない造りになってるもんだが…",
                    "translation": "大多都会设计成[BR]让人难以[BR]轻易前进的构造[BR]但是…",
                    "direction": "v",
                    "font_size": 22,
                },
            ]
        },
        auto_initial_snapshot=False,
    )

    audit = run_qa_audit(folder, check_inpaint_cv=True, check_font_glyphs=False)
    cats = set(audit["issues_by_category"].keys())
    assert "toc_alignment_or_merge_error" in cats
    assert "toc_unmasked_raw_text" in cats
    assert "running_header_book_title" in cats
    assert "text_overflows_bubble" in cats
    assert "bubble_underfilled_font" in cats
    assert "cross_lobe_dangling_clause" in cats
