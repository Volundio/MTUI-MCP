"""Phase 2 (Bucket 2-B `2.9-b` Narrowed) tests for `LiSu` middle-dot fallback and `richtext.v1` lifecycle guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import mtui_mcp.project_store as store_mod
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import (
    _is_lisu_font_family,
    apply_region_updates_to_page,
    load_page_json,
    save_page_json_atomic,
)
from mtui_mcp.richtext_builder import (
    apply_span_styles_to_region,
    is_rich_text_document,
    sync_region_text_update,
)


def _init_page_with_regions(folder: Path, regions: list[dict], name: str = "001.png") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    img_path = folder / name
    Image.fromarray(np.full((480, 360, 3), 255, dtype=np.uint8)).save(img_path)
    paths = resolve_page_paths(img_path)
    save_page_json_atomic(
        paths,
        str(img_path.resolve()),
        {"regions": regions},
        auto_initial_snapshot=False,
    )
    return img_path


def test_lisu_middle_dot_inline_fallback_creation_and_idempotence(tmp_path: Path) -> None:
    """`LiSu` / `SIMLI` normalizes `・ -> ·` and injects `FZBeiWeiKaiShu-S19` strictly on `·`, without affecting non-LiSu fonts."""
    for sel in ("LiSu", "lisu", "LiSu::Regular", "SIMLI", "SIMLI.TTF", "隶书", "LiSu [Foundry]"):
        assert _is_lisu_font_family(sel) is True
    for non_lisu in ("FZHei-B01", "STLiti", "FZXiangLi-S17", "FZZhunYuan-M02", ""):
        assert _is_lisu_font_family(non_lisu) is False

    page = _init_page_with_regions(
        tmp_path / "lisu_create",
        [
            {
                "lines": [[[40.0, 40.0], [120.0, 40.0], [120.0, 320.0], [40.0, 320.0]]],
                "text": "【ベル・クラネル】",
                "translation": "【贝尔・克朗尼】",
                "font_family": "LiSu",
                "font_size": 32,
                "direction": "v",
            },
            {
                "lines": [[[140.0, 40.0], [320.0, 40.0], [320.0, 110.0], [140.0, 110.0]]],
                "text": "ベル・クラネル",
                "translation": "贝尔・克朗尼",
                "font_family": "SIMLI",
                "font_size": 28,
                "direction": "h",
            },
            {
                "lines": [[[140.0, 140.0], [220.0, 140.0], [220.0, 380.0], [140.0, 380.0]]],
                "text": "【ベル・クラネル】",
                "translation": "【贝尔·克朗尼】",
                "font_family": "LiSu::Regular",
                "bold": True,
                "font_size": 32,
                "direction": "v",
            },
            {
                "lines": [[[240.0, 140.0], [320.0, 140.0], [320.0, 380.0], [240.0, 380.0]]],
                "text": "【ベル・クラネル】",
                "translation": "【贝尔・克朗尼】",
                "font_family": "FZHei-B01",
                "font_size": 32,
                "direction": "v",
            },
        ],
    )

    paths = resolve_page_paths(page)
    img_key, saved = load_page_json(paths)
    r_vert, r_horiz, r_bold, r_hei = saved["regions"]

    # 1. Vertical LiSu: `【贝尔・克朗尼】` -> `︻贝尔·克朗尼︼`, ONLY `·` gets FZBeiWeiKaiShu-S19
    assert r_vert["translation"] == "︻贝尔·克朗尼︼"
    inlines_v = r_vert["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_v] == [
        ("︻贝尔", {}),
        ("·", {"fontFamily": "FZBeiWeiKaiShu-S19"}),
        ("克朗尼︼", {}),
    ]

    # 2. Horizontal SIMLI: `贝尔・克朗尼` -> `贝尔·克朗尼`, ONLY `·` gets FZBeiWeiKaiShu-S19
    assert r_horiz["translation"] == "贝尔·克朗尼"
    inlines_h = r_horiz["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_h] == [
        ("贝尔", {}),
        ("·", {"fontFamily": "FZBeiWeiKaiShu-S19"}),
        ("克朗尼", {}),
    ]

    # 3. Bold LiSu::Regular: `::Regular` stripped, `bold: True` preserved on all runs alongside `·` fallback
    assert r_bold["font_family"] == "LiSu"
    assert r_bold["bold"] is True
    inlines_b = r_bold["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_b] == [
        ("︻贝尔", {"bold": True}),
        ("·", {"bold": True, "fontFamily": "FZBeiWeiKaiShu-S19"}),
        ("克朗尼︼", {"bold": True}),
    ]

    # 4. Non-LiSu (`FZHei-B01`) has native centered `·`: zero unnecessary `translation_rich`
    assert r_hei["translation"] == "︻贝尔·克朗尼︼"
    assert "translation_rich" not in r_hei

    # 5. Re-saving atomically is strictly idempotent
    save_page_json_atomic(paths, img_key, saved, auto_initial_snapshot=False)
    _, saved_again = load_page_json(resolve_page_paths(page))
    assert saved_again["regions"] == saved["regions"]


def test_guard_a_sync_region_text_update_zero_punct_fallback_bleed(tmp_path: Path) -> None:
    """Guard (a): `sync_region_text_update` never bleeds punctuation-fallback `fontFamily` onto replaced/inserted text."""
    page = _init_page_with_regions(
        tmp_path / "lisu_edit",
        [
            {
                "lines": [[[40.0, 40.0], [140.0, 40.0], [140.0, 340.0], [40.0, 340.0]]],
                "text": "【ベル・クラネル】",
                "translation": "【贝尔・克朗尼】",
                "font_family": "LiSu",
                "font_size": 32,
                "direction": "v",
            }
        ],
    )

    # 1. End-to-end `apply_region_updates_to_page`: `"【贝尔·克朗尼】" -> "【贝尔和艾丝】"` must NOT bleed FZBeiWeiKaiShu-S19!
    refreshed, updated = apply_region_updates_to_page(
        page,
        [{"region_index": 0, "translation": "【贝尔和艾丝】"}],
    )
    assert updated[0]["has_rich_text"] is False
    assert updated[0]["translation_rich"] is None
    _, saved = load_page_json(refreshed)
    r0 = saved["regions"][0]
    assert r0["font_family"] == "LiSu"
    assert r0["translation"] == "︻贝尔和艾丝︼"
    assert "translation_rich" not in r0

    # 2. Single-char replace directly on `·` (`"︻贝尔·克朗尼︼" -> "︻贝尔和克朗尼︼"`)
    reg_single = {
        "font_family": "LiSu",
        "direction": "v",
        "translation": "︻贝尔·克朗尼︼",
        "translation_rich": {
            "format": "richtext.v1",
            "blocks": [
                {
                    "type": "paragraph",
                    "inlines": [
                        {"type": "text", "text": "︻贝尔", "style": {}},
                        {"type": "text", "text": "·", "style": {"fontFamily": "FZBeiWeiKaiShu-S19"}},
                        {"type": "text", "text": "克朗尼︼", "style": {}},
                    ],
                }
            ],
        },
    }
    sync_region_text_update(reg_single, "︻贝尔和克朗尼︼")
    assert "translation_rich" not in reg_single

    # 3. Replacing `·` with natively supported punctuation `！` must NOT inherit FZBeiWeiKaiShu-S19
    reg_punct = {
        "font_family": "LiSu",
        "direction": "v",
        "translation": "︻贝尔·",
        "translation_rich": {
            "format": "richtext.v1",
            "blocks": [
                {
                    "type": "paragraph",
                    "inlines": [
                        {"type": "text", "text": "︻贝尔", "style": {}},
                        {"type": "text", "text": "·", "style": {"fontFamily": "FZBeiWeiKaiShu-S19"}},
                    ],
                }
            ],
        },
    }
    sync_region_text_update(reg_punct, "︻贝尔！")
    assert "translation_rich" not in reg_punct

    # 4. Inserting Hanzi right after trailing `·` AND right before leading index-0 `·`
    reg_ins_after = {
        "font_family": "LiSu",
        "direction": "v",
        "translation": "︻贝尔·",
        "translation_rich": {
            "format": "richtext.v1",
            "blocks": [
                {
                    "type": "paragraph",
                    "inlines": [
                        {"type": "text", "text": "︻贝尔", "style": {}},
                        {"type": "text", "text": "·", "style": {"fontFamily": "FZBeiWeiKaiShu-S19"}},
                    ],
                }
            ],
        },
    }
    sync_region_text_update(reg_ins_after, "︻贝尔·小兔子")
    inlines_after = reg_ins_after["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_after] == [
        ("︻贝尔", {}),
        ("·", {"fontFamily": "FZBeiWeiKaiShu-S19"}),
        ("小兔子", {}),
    ]

    reg_ins_before = {
        "font_family": "LiSu",
        "direction": "v",
        "translation": "·克",
        "translation_rich": {
            "format": "richtext.v1",
            "blocks": [
                {
                    "type": "paragraph",
                    "inlines": [
                        {"type": "text", "text": "·", "style": {"fontFamily": "FZBeiWeiKaiShu-S19"}},
                        {"type": "text", "text": "克", "style": {}},
                    ],
                }
            ],
        },
    }
    sync_region_text_update(reg_ins_before, "艾·丝")
    inlines_before = reg_ins_before["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_before] == [
        ("艾", {}),
        ("·", {"fontFamily": "FZBeiWeiKaiShu-S19"}),
        ("丝", {}),
    ]

    # 5. Non-font styles (e.g. `color`) on surrounding/punct cells ARE preserved while `fontFamily` is stripped,
    #    and intentional multi-char user `fontFamily` spans (with Hanzi) remain 100% intact!
    reg_colored = {
        "font_family": "LiSu",
        "direction": "v",
        "translation": "·",
        "translation_rich": {
            "format": "richtext.v1",
            "blocks": [
                {
                    "type": "paragraph",
                    "inlines": [
                        {"type": "text", "text": "·", "style": {"color": "#cc2200", "fontFamily": "FZBeiWeiKaiShu-S19"}},
                    ],
                }
            ],
        },
    }
    sync_region_text_update(reg_colored, "火焰")
    inlines_col = reg_colored["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_col] == [
        ("火焰", {"color": "#cc2200"}),
    ]

    reg_user_span = {"font_family": "FZHei-B01", "direction": "v", "translation": "看招[BR]超电磁炮！？"}
    apply_span_styles_to_region(
        reg_user_span,
        spans=[{"match": "超电磁炮！？", "fontFamily": "FZYaSong-DB-GBK"}],
    )
    sync_region_text_update(reg_user_span, "看招\n最强超电磁炮！？")
    assert is_rich_text_document(reg_user_span.get("translation_rich"))
    assert "FZYaSong-DB-GBK" in json.dumps(reg_user_span["translation_rich"], ensure_ascii=False)


def test_guard_b_font_family_switch_strips_or_refreshes_punct_fallbacks(tmp_path: Path, monkeypatch) -> None:
    """Guard (b): Switching `font_family` away from `LiSu` / `Arphic Tankuin Bold GB` strips obsolete punctuation `fontFamily` spans."""
    page = _init_page_with_regions(
        tmp_path / "lisu_switch",
        [
            {
                "lines": [[[40.0, 40.0], [120.0, 40.0], [120.0, 320.0], [40.0, 320.0]]],
                "text": "【ベル・クラネル】",
                "translation": "【贝尔・克朗尼】",
                "font_family": "LiSu",
                "font_size": 32,
                "direction": "v",
            },
            {
                "lines": [[[140.0, 40.0], [220.0, 40.0], [220.0, 320.0], [140.0, 320.0]]],
                "text": "【ベル・クラネル】",
                "translation": "【贝尔·克朗尼】",
                "font_family": "LiSu",
                "bold": True,
                "font_size": 32,
                "direction": "v",
            },
            {
                "lines": [[[240.0, 40.0], [320.0, 40.0], [320.0, 320.0], [240.0, 320.0]]],
                "text": "『作品』",
                "translation": "﹁作品﹂",
                "font_family": "Arphic Tankuin Bold GB",
                "font_size": 28,
                "direction": "v",
                "translation_rich": {
                    "format": "richtext.v1",
                    "blocks": [
                        {
                            "type": "paragraph",
                            "inlines": [
                                {"type": "text", "text": "﹁", "style": {"fontFamily": "Source Han Serif CN::Heavy"}},
                                {"type": "text", "text": "作品", "style": {}},
                                {"type": "text", "text": "﹂", "style": {"fontFamily": "Source Han Serif CN::Heavy"}},
                            ],
                        }
                    ],
                },
            },
        ],
    )

    # Confirm initial state has `FZBeiWeiKaiShu-S19` on regions 0 and 1
    _, init_data = load_page_json(resolve_page_paths(page))
    assert "FZBeiWeiKaiShu-S19" in json.dumps(init_data["regions"][0]["translation_rich"], ensure_ascii=False)
    assert "FZBeiWeiKaiShu-S19" in json.dumps(init_data["regions"][1]["translation_rich"], ensure_ascii=False)

    # Switch region 0 (`LiSu -> FZHei-B01`), region 1 (`LiSu+bold -> FZBeiWeiKaiShu-S19`), region 2 (`Tankuin -> FZHei-B01`)
    refreshed, updated = apply_region_updates_to_page(
        page,
        [
            {"region_index": 0, "font_family": "FZHei-B01"},
            {"region_index": 1, "font_family": "FZBeiWeiKaiShu-S19"},
            {"region_index": 2, "font_family": "FZHei-B01"},
        ],
    )
    assert updated[0]["has_rich_text"] is False
    assert updated[0]["translation_rich"] is None
    assert updated[2]["has_rich_text"] is False
    assert updated[2]["translation_rich"] is None

    _, after_data = load_page_json(refreshed)
    r0, r1, r2 = after_data["regions"]
    assert r0["font_family"] == "FZHei-B01"
    assert "translation_rich" not in r0

    # Region 1 kept `bold: True` and collapsed the 3 split runs back into 1 clean bold run with NO `fontFamily`!
    assert r1["font_family"] == "FZBeiWeiKaiShu-S19"
    assert r1["bold"] is True
    assert r1["translation_rich"]["blocks"][0]["inlines"] == [
        {"type": "text", "text": "︻贝尔·克朗尼︼", "style": {"bold": True}}
    ]

    assert r2["font_family"] == "FZHei-B01"
    assert "translation_rich" not in r2

    # Also verify switching between two fonts that BOTH need fallback (`LiSu` -> `FZCuSong-B09` on `︙`) refreshes the fallback font!
    orig_check_missing = store_mod.check_missing_glyphs

    def _mock_check_missing(ff: str, texts) -> list[str]:
        combined = texts if isinstance(texts, str) else "".join(texts)
        if "fzcusong" in ff.casefold() and "︙" in combined:
            return ["︙"]
        if any(k in ff.casefold() for k in ("source han serif", "fzyasong", "fzhei", "fzbeiwei")):
            return []
        return orig_check_missing(ff, texts)

    monkeypatch.setattr(store_mod, "check_missing_glyphs", _mock_check_missing)
    page_refresh = _init_page_with_regions(
        tmp_path / "lisu_refresh",
        [
            {
                "lines": [[[40.0, 40.0], [120.0, 40.0], [120.0, 260.0], [40.0, 260.0]]],
                "text": "なに……",
                "translation": "什么︙",
                "font_family": "LiSu",
                "font_size": 28,
                "direction": "v",
                "translation_rich": {
                    "format": "richtext.v1",
                    "blocks": [
                        {
                            "type": "paragraph",
                            "inlines": [
                                {"type": "text", "text": "什么", "style": {}},
                                {"type": "text", "text": "︙", "style": {"fontFamily": "FZBeiWeiKaiShu-S19"}},
                            ],
                        }
                    ],
                },
            }
        ],
    )
    refreshed_cu, _ = apply_region_updates_to_page(
        page_refresh,
        [{"region_index": 0, "font_family": "FZCuSong-B09"}],
    )
    _, cu_data = load_page_json(refreshed_cu)
    inlines_cu = cu_data["regions"][0]["translation_rich"]["blocks"][0]["inlines"]
    assert [(inl["text"], inl.get("style", {})) for inl in inlines_cu] == [
        ("什么", {}),
        ("︙", {"fontFamily": "Source Han Serif CN::Heavy"}),
    ]
