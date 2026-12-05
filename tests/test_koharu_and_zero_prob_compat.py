"""Regression tests for upstream manga-translator-ui c513ab17d48a compatibility (S1-S4):
- S1: Preserve `prob == 0.0` (explicit `is None` check instead of falsy `or 1.0`) in `engine_worker`, `project_store`, and `qa_auditor`, and avoid spurious JSON commits on blank `""` OCR.
- S2: Align `regions` 1-for-1 with `items_to_process` (and preserve `estimated_line_count` on 1-box multi-line regions) in `engine_worker.ocr_or_translate_regions`.
- S3: Check vertical cues (`alignment == "left"` with multi-line breaks or vertical punctuation) on 1-box `direction="auto"` regions in `apply_project_richtext_rules`.
- S4: 1-box multi-column `koharu_layout_highres` region end-to-end compatibility across `project_store`, `qa_auditor`, and `richtext_builder`.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mtui_mcp import gui_bridge
from mtui_mcp.path_resolver import resolve_page_paths
from mtui_mcp.project_store import format_region_summary, get_page_details_dict, save_page_json_atomic
from mtui_mcp.qa_auditor import audit_single_page
from mtui_mcp.richtext_builder import apply_project_richtext_rules
from mtui_mcp.worker import engine_worker


def _install_fake_worker_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ocr_fn: Any,
    trans_fn: Any,
) -> None:
    class FakeOcr:
        ocr48px = "48px"
        openai_ocr = "openai_ocr"

        def __new__(cls, value: str) -> str:
            if value in ("48px", "openai_ocr"):
                return value
            raise ValueError(value)

    class FakeTranslator:
        openai_hq = "openai_hq"

        def __new__(cls, value: str) -> str:
            if value == "openai_hq":
                return value
            raise ValueError(value)

    class FakeQuad:
        def __init__(self, pts: np.ndarray, text: str = "", prob: float = 1.0) -> None:
            self.pts = pts
            self.text = text
            self.prob = prob

    class FakeOcrSvc:
        device = "cpu"

        def _get_current_config(self) -> Any:
            return types.SimpleNamespace(ocr=FakeOcr.openai_ocr)

        async def prepare_model(self, ocr_type: Any) -> None:
            pass

    class FakeTransSvc:
        async def translate_text_batch(self, texts: list[str], **kwargs: Any) -> list[Any]:
            return await trans_fn(texts, **kwargs)

    fake_cfg_svc = types.SimpleNamespace(
        _load_configs_with_priority=lambda: None,
        get_config=lambda: types.SimpleNamespace(app=types.SimpleNamespace(editor_ocr="openai_ocr")),
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "manga_translator", types.ModuleType("manga_translator"))
    monkeypatch.setitem(sys.modules, "manga_translator.utils", types.SimpleNamespace(Quadrilateral=FakeQuad))
    monkeypatch.setitem(
        sys.modules,
        "manga_translator.config",
        types.SimpleNamespace(Ocr=FakeOcr, Translator=FakeTranslator),
    )
    monkeypatch.setitem(
        sys.modules,
        "manga_translator.ocr",
        types.SimpleNamespace(dispatch=ocr_fn, ocr_cache={}),
    )
    monkeypatch.setitem(
        sys.modules,
        "services",
        types.SimpleNamespace(
            get_config_service=lambda: fake_cfg_svc,
            get_ocr_service=lambda: FakeOcrSvc(),
            get_translation_service=lambda: FakeTransSvc(),
        ),
    )


def test_s1_zero_prob_preserved_and_blank_ocr_no_spurious_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page_path = tmp_path / "001.png"
    Image.fromarray(np.full((240, 200, 3), 255, dtype=np.uint8)).save(page_path)
    paths = resolve_page_paths(page_path)
    save_page_json_atomic(
        paths,
        str(page_path.resolve()),
        {
            "regions": [
                {
                    "lines": [[[40.0, 30.0], [120.0, 30.0], [120.0, 150.0], [40.0, 150.0]]],
                    "text": "元の台詞",
                    "texts": ["元の台詞"],
                    "translation": "原台词",
                    "prob": 0.0,
                    "direction": "v",
                    "alignment": "left",
                },
                {
                    "lines": [[[130.0, 30.0], [180.0, 30.0], [180.0, 150.0], [130.0, 150.0]]],
                    "text": "",
                    "texts": [""],
                    "translation": "",
                    "prob": 0.0,
                    "direction": "v",
                    "alignment": "left",
                },
                {
                    "lines": [[[10.0, 170.0], [180.0, 170.0], [180.0, 210.0], [10.0, 210.0]]],
                    "text": "テスト",
                    "texts": ["テスト"],
                    "translation": "测试",
                    "prob": None,
                    "direction": "h",
                    "alignment": "center",
                },
            ]
        },
        auto_initial_snapshot=False,
    )

    # 1. project_store.format_region_summary: 0.0 -> 0.0, None -> 1.0
    s0 = format_region_summary(0, {"lines": [], "prob": 0.0})
    s_none = format_region_summary(1, {"lines": [], "prob": None})
    s_missing = format_region_summary(2, {"lines": []})
    assert s0["ocr_prob"] == 0.0
    assert s_none["ocr_prob"] == 1.0
    assert s_missing["ocr_prob"] == 1.0

    # 2. qa_auditor: prob == 0.0 with non-empty source_text triggers low_ocr_confidence; empty source_text or None does not
    paths = resolve_page_paths(page_path)
    assert paths.json_exists is True
    qa_rep = audit_single_page(paths, check_inpaint_cv=False, check_font_glyphs=False)
    assert qa_rep["region_count"] == 3
    low_prob_regs = [
        iss["region_index"]
        for iss in qa_rep["issues"]
        if iss["category"] == "low_ocr_confidence"
    ]
    assert low_prob_regs == [0]

    # 3. engine_worker.ocr_or_translate_regions: blank API OCR returns text="", prob=0.0 -> ocr_prob=0.0 and committed=False
    async def fake_blank_ocr(
        ocr_key: Any,
        image: np.ndarray,
        quads: list[Any],
        ocr_cfg: Any,
        device: str,
        verbose: bool = False,
        runtime_config: Any = None,
        bubble_mask: Any = None,
        cancel_check: Any = None,
    ) -> list[Any]:
        return [types.SimpleNamespace(pts=q.pts, text="", prob=0.0) for q in quads]

    async def fake_trans(texts: list[str], **kwargs: Any) -> list[Any]:
        return [types.SimpleNamespace(translated_text="新译文") for _ in texts]

    _install_fake_worker_modules(monkeypatch, ocr_fn=fake_blank_ocr, trans_fn=fake_trans)
    rt = engine_worker.EngineRuntime(str(tmp_path))
    rt._initialized = True

    before_bytes = paths.json_path.read_bytes()
    res_blank = rt.ocr_or_translate_regions(
        {
            "display_base_path": str(page_path),
            "json_path": str(paths.json_path),
            "region_indices": [0],
            "run_ocr": True,
            "run_translate": False,
            "commit": True,
        }
    )
    assert res_blank["status"] == "ok"
    assert res_blank["committed"] is False
    assert res_blank["results"][0]["source_text"] == ""
    assert res_blank["results"][0]["ocr_prob"] == 0.0
    assert paths.json_path.read_bytes() == before_bytes


def test_s2_aligned_regions_and_estimated_line_count_in_translate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page_path = tmp_path / "002.png"
    Image.fromarray(np.full((300, 300, 3), 255, dtype=np.uint8)).save(page_path)
    paths = resolve_page_paths(page_path)
    save_page_json_atomic(
        paths,
        str(page_path.resolve()),
        {
            "regions": [
                {
                    "lines": [[[10.0, 10.0], [50.0, 10.0], [50.0, 80.0], [10.0, 80.0]]],
                    "text": "一枠目",
                    "texts": ["一枠目"],
                    "translation": "第一框",
                    "direction": "v",
                    "alignment": "center",
                },
                {
                    "lines": [[[60.0, 10.0], [100.0, 10.0], [100.0, 80.0], [60.0, 80.0]]],
                    "text": "二枠目",
                    "texts": ["二枠目"],
                    "translation": "第二框",
                    "direction": "v",
                    "alignment": "center",
                },
                {
                    # koharu_layout_highres 1-box multi-column block region at index 2
                    "lines": [[[110.0, 20.0], [280.0, 20.0], [280.0, 150.0], [110.0, 150.0]]],
                    "text": "まさか本当に来るとは思わなかった",
                    "texts": ["まさか本当に来るとは思わなかった"],
                    "translation": "没想到[BR]你真的[BR]会过来",
                    "direction": "v",
                    "alignment": "left",
                },
            ]
        },
        auto_initial_snapshot=False,
    )

    captured_calls: list[dict[str, Any]] = []

    async def fake_ocr(*args: Any, **kwargs: Any) -> list[Any]:
        quads = args[2]
        return [types.SimpleNamespace(pts=q.pts, text="カスタム文字", prob=0.9) for q in quads]

    async def fake_trans(texts: list[str], **kwargs: Any) -> list[Any]:
        captured_calls.append({"texts": list(texts), "kwargs": kwargs})
        return [types.SimpleNamespace(translated_text=f"译:{t}") for t in texts]

    _install_fake_worker_modules(monkeypatch, ocr_fn=fake_ocr, trans_fn=fake_trans)
    rt = engine_worker.EngineRuntime(str(tmp_path))
    rt._initialized = True

    res = rt.ocr_or_translate_regions(
        {
            "display_base_path": str(page_path),
            "json_path": str(paths.json_path),
            "region_indices": [2],
            "custom_boxes_xyxy": [[15.0, 180.0, 95.0, 260.0]],
            "run_ocr": False,
            "run_translate": True,
            "translator": "openai_hq",
            "commit": True,
        }
    )
    assert res["status"] == "ok"
    assert res["committed"] is True
    assert len(captured_calls) == 1
    passed_regions = captured_calls[0]["kwargs"]["regions"]
    assert len(passed_regions) == 2
    assert passed_regions[0]["text"] == "まさか本当に来るとは思わなかった"
    assert passed_regions[0]["estimated_line_count"] == 3
    assert passed_regions[1] == {
        "lines": [[[15.0, 180.0], [95.0, 180.0], [95.0, 260.0], [15.0, 260.0]]],
        "texts": [""],
    }


def test_s3_and_s4_koharu_single_box_multicol_compat_and_gui_docstring(tmp_path: Path) -> None:
    # S4 docstring hygiene: dated `(db60bb48)` parenthetical removed from gui_bridge module docstring
    assert "db60bb48" not in (gui_bridge.__doc__ or "")

    # S3a: Wide 1-box region (`w=180 > h=120`) with `direction="auto"` + `alignment="left"` + multi-line `[BR]` -> vertical rules
    koharu_auto_reg: dict[str, Any] = {
        "lines": [[[50.0, 40.0], [230.0, 40.0], [230.0, 160.0], [50.0, 160.0]]],
        "translation": "难道说[BR]是真的！？[BR]太好了",
        "direction": "auto",
        "alignment": "left",
    }
    assert apply_project_richtext_rules(koharu_auto_reg) is True
    inlines_v = [
        inl
        for blk in koharu_auto_reg["translation_rich"]["blocks"]
        for inl in blk["inlines"]
    ]
    assert any(inl.get("type") == "tcy" for inl in inlines_v)

    # S3b: Wide 1-box region (`w=180 > h=120`) with `direction="auto"` + vertical presentation brackets -> vertical rules
    vert_punct_reg: dict[str, Any] = {
        "lines": [[[50.0, 40.0], [230.0, 40.0], [230.0, 160.0], [50.0, 160.0]]],
        "translation": "﹁真的！？﹂",
        "direction": "auto",
        "alignment": "auto",
    }
    assert apply_project_richtext_rules(vert_punct_reg) is True
    inlines_vp = [
        inl
        for blk in vert_punct_reg["translation_rich"]["blocks"]
        for inl in blk["inlines"]
    ]
    assert any(inl.get("type") == "tcy" for inl in inlines_vp)

    # S3c: Wide 1-box horizontal regions (`alignment="center"` multi-line, or `alignment="left"` single-line TOC) stay horizontal
    horiz_multiline_reg: dict[str, Any] = {
        "lines": [[[20.0, 40.0], [260.0, 40.0], [260.0, 110.0], [20.0, 110.0]]],
        "translation": "Really!?[BR]Yes!!",
        "direction": "auto",
        "alignment": "center",
    }
    assert apply_project_richtext_rules(horiz_multiline_reg) is False
    assert "translation_rich" not in horiz_multiline_reg

    horiz_toc_reg: dict[str, Any] = {
        "lines": [[[20.0, 40.0], [260.0, 40.0], [260.0, 76.0], [20.0, 76.0]]],
        "translation": "第1话 真的！？ …… 05",
        "direction": "auto",
        "alignment": "left",
    }
    assert apply_project_richtext_rules(horiz_toc_reg) is False
    assert "translation_rich" not in horiz_toc_reg

    # S4: Persisted koharu_layout_highres 1-box multi-column vertical region through project_store & qa_auditor
    page_path = tmp_path / "003.png"
    Image.fromarray(np.full((400, 320, 3), 255, dtype=np.uint8)).save(page_path)
    paths = resolve_page_paths(page_path)
    save_page_json_atomic(
        paths,
        str(page_path.resolve()),
        {
            "regions": [
                {
                    "lines": [[[60.0, 50.0], [260.0, 50.0], [260.0, 170.0], [60.0, 170.0]]],
                    "center": [160.0, 110.0],
                    "text": "まさか本当に来るとは思わなかったぞ",
                    "texts": ["まさか本当に来るとは思わなかったぞ"],
                    "translation": "没想到你[BR]真的会来[BR]这种地方",
                    "font_size": 24,
                    "font_family": "FZHei-B01",
                    "direction": "v",
                    "alignment": "left",
                    "prob": 0.92,
                }
            ]
        },
        auto_initial_snapshot=False,
    )

    details = get_page_details_dict(page_path)
    reg_info = details["regions"][0]
    assert reg_info["polygon_count"] == 1
    assert reg_info["line_count"] == 3
    assert reg_info["direction"] == "v"
    assert reg_info["alignment"] == "left"

    paths = resolve_page_paths(page_path)
    assert paths.json_exists is True
    qa_rep = audit_single_page(
        paths,
        check_inpaint_cv=False,
        check_font_glyphs=False,
        default_alignment="left",
    )
    assert qa_rep["region_count"] == 1
    bad_cats = {
        iss["category"]
        for iss in qa_rep["issues"]
        if iss["category"] in ("missing_json", "vertical_alignment_mismatch", "direction_aspect_mismatch", "unbalanced_linebreak_columns")
    }
    assert bad_cats == set()

    # Ensure raw JSON stays valid UTF-8 and preserves 1-box structure
    saved_raw = json.loads(paths.json_path.read_text(encoding="utf-8"))
    saved_reg = next(iter(saved_raw.values()))["regions"][0]
    assert len(saved_reg["lines"]) == 1
