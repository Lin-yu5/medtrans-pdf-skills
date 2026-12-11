#!/usr/bin/env python3
"""
End-to-end self-test for the foliotrans-pdf skill (no LLM API required).
Tests extract.py -> chunked translation -> render.py -> bilingual PDF & DOCX.
"""

import json
import os
import subprocess
import sys
import tempfile
import zipfile

from unittest.mock import patch

import pymupdf

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import engine
from engine import (
    _expansion_is_free,
    _extract_page_logical_blocks,
    _plan_textbox_placement,
    _resolve_font_spec,
    _resolve_fontname,
    clean_ocr_text,
    count_overlaps,
    detect_block_alignment,
    is_translatable,
    ocr_page_image_regions,
    render_translated_pdf,
)
from render import _normalize_id_map


def test_unit_helpers():
    assert is_translatable("Cerebral Palsy")
    assert not is_translatable("12345")
    assert not is_translatable("A")
    assert clean_ocr_text("----") == ""
    assert clean_ocr_text("  GMFCS Level I  ") == "GMFCS Level I"
    assert _resolve_fontname("zh-TW", "mingti") == "china-ts"
    assert _resolve_fontname("zh-TW", "heiti") == "china-ss"
    assert _resolve_fontname("en", "mingti") == "helv"


def test_ocr_page_image_regions_no_rect_mutation():
    """Regression test: ocr_rect.intersect(erec) must not mutate ocr_rect across existing_rects."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=595, height=842)
        # First native block near top, second native block further down
        page.insert_textbox(pymupdf.Rect(50, 50, 300, 90), "First native block", fontsize=12)
        page.insert_textbox(pymupdf.Rect(50, 200, 300, 250), "Second native block", fontsize=12)

        td = page.get_text("dict")
        native_rects = [pymupdf.Rect(b["bbox"]) for b in td["blocks"] if b["type"] == 0]
        assert len(native_rects) >= 2

        inv_scale = 150.0 / 72.0

        def rect_to_box(r):
            return [
                [r.x0 * inv_scale, r.y0 * inv_scale],
                [r.x1 * inv_scale, r.y0 * inv_scale],
                [r.x1 * inv_scale, r.y1 * inv_scale],
                [r.x0 * inv_scale, r.y1 * inv_scale],
            ]

        second_rect = native_rects[1]
        non_overlapping_rect = pymupdf.Rect(50, 400, 260, 440)
        fake_ocr_results = [
            (rect_to_box(second_rect), "Overlapping second block", 0.95),
            (rect_to_box(non_overlapping_rect), "Diagram label", 0.92),
        ]

        with patch.object(engine, "get_ocr_engine", return_value=lambda _img: (fake_ocr_results, None)):
            regions = ocr_page_image_regions(page, min_confidence=0.55)

        assert len(regions) == 1, f"Expected 1 non-overlapping OCR region, got: {regions}"
        assert regions[0]["text"] == "Diagram label"
        bx0, by0, bx1, by1 = regions[0]["bbox"]
        assert bx1 > bx0 and by1 > by0, f"Invalid OCR bbox returned: {regions[0]['bbox']}"
        out_rect = pymupdf.Rect(regions[0]["bbox"])
        assert out_rect.is_valid and not out_rect.is_empty
        assert abs(bx0 - 50.0) < 1.0 and abs(by0 - 400.0) < 1.0
        assert abs(bx1 - 260.0) < 1.0 and abs(by1 - 440.0) < 1.0
    finally:
        doc.close()


def test_font_spec_and_proportional_metrics():
    """Verify _resolve_font_spec picks system proportional fonts on Windows and falls back cleanly."""
    with patch("os.path.isfile", return_value=False):
        fname, fpath = _resolve_font_spec("zh-TW", "heiti")
        assert fname == "china-ss" and fpath is None
        fname_m, fpath_m = _resolve_font_spec("zh-TW", "mingti")
        assert fname_m == "china-ts" and fpath_m is None

    if os.name == "nt" and os.path.isfile(r"C:\Windows\Fonts\msjh.ttc"):
        fname, fpath = _resolve_font_spec("zh-TW", "heiti")
        assert fpath and fpath.lower().endswith("msjh.ttc")
        fobj = pymupdf.Font(fontfile=fpath)
        assert fobj.text_length("OT 45", fontsize=12) < 50.0


def test_detect_block_alignment_no_false_center():
    """Wide blocks and bullet/list blocks must never be classified as TEXT_ALIGN_CENTER."""
    wide_block = {"bbox": [50.0, 100.0, 545.0, 116.0], "lines": [], "text": "Wide paragraph spanning page"}
    assert detect_block_alignment(wide_block, 595.0) == pymupdf.TEXT_ALIGN_LEFT

    bullet_block = {"bbox": [120.0, 100.0, 475.0, 116.0], "lines": [], "text": "– Centered-looking bullet line"}
    assert detect_block_alignment(bullet_block, 595.0) == pymupdf.TEXT_ALIGN_LEFT

    numbered_block = {"bbox": [120.0, 100.0, 475.0, 116.0], "lines": [], "text": "1. Centered-looking numbered line"}
    assert detect_block_alignment(numbered_block, 595.0) == pymupdf.TEXT_ALIGN_LEFT

    short_center_title = {"bbox": [210.0, 70.0, 385.0, 100.0], "lines": [], "text": "OT Evaluation"}
    assert detect_block_alignment(short_center_title, 595.0) == pymupdf.TEXT_ALIGN_CENTER

    # Wide >= 18pt heading should center; wide < 18pt body text must stay left-aligned
    wide_heading = {
        "bbox": [76.1, 121.2, 518.7, 156.6],
        "font_size": 26.6,
        "lines": [],
        "text": "OT for Neurodegenerative Disease",
    }
    assert detect_block_alignment(wide_heading, 595.0) == pymupdf.TEXT_ALIGN_CENTER

    wide_body = {
        "bbox": [76.1, 200.0, 518.7, 215.0],
        "font_size": 12.0,
        "lines": [],
        "text": "Regular wide body text block",
    }
    assert detect_block_alignment(wide_body, 595.0) == pymupdf.TEXT_ALIGN_LEFT


def test_block_splitting_bullets_tables_and_orange_annotations():
    """Verify logical block splitting, bullet normalization, table separation, and inline orange note preservation."""
    fake_dict = {
        "blocks": [
            {
                "type": 0,
                "bbox": [45.4, 580.0, 400.0, 650.0],
                "lines": [
                    {
                        "bbox": [78.8, 582.1, 361.4, 598.6],
                        "spans": [
                            {"bbox": [78.8, 582.1, 158.5, 598.6], "size": 12.4, "color": 0x0, "text": "interventions "},
                            {"bbox": [158.5, 586.1, 361.4, 597.7], "size": 8.7, "color": 0xED7D31, "text": "ㆿ䵊㔀摑"},
                        ],
                    },
                    {
                        "bbox": [45.4, 597.7, 275.0, 617.5],
                        "spans": [
                            {"bbox": [45.4, 600.2, 50.6, 616.9], "size": 14.9, "color": 0x0, "text": "\x87"},
                            {"bbox": [50.6, 597.7, 56.5, 617.5], "size": 14.9, "color": 0x0, "text": " "},
                            {"bbox": [56.5, 597.7, 221.9, 617.5], "size": 14.9, "color": 0x0, "text": "Inpatient rehabilitation"},
                            {"bbox": [222.0, 603.1, 275.0, 616.2], "size": 9.9, "color": 0xED7D31, "text": "ḍ攠㗝"},
                        ],
                    },
                    {
                        "bbox": [67.7, 620.0, 350.0, 636.0],
                        "spans": [
                            {"bbox": [67.7, 620.0, 74.4, 636.0], "size": 12.4, "color": 0x0, "text": "Ă"},
                            {"bbox": [74.4, 620.0, 78.8, 636.0], "size": 12.4, "color": 0x0, "text": " "},
                            {"bbox": [78.8, 620.0, 350.0, 636.0], "size": 12.4, "color": 0x0, "text": "daily therapy sessions"},
                        ],
                    },
                ],
            },
            {
                "type": 0,
                "bbox": [30.3, 660.0, 270.0, 690.0],
                "lines": [
                    {
                        "bbox": [30.3, 660.0, 62.7, 673.2],
                        "spans": [{"bbox": [30.3, 660.0, 62.7, 673.2], "size": 9.9, "color": 0x0, "text": "Stage I"}],
                    },
                    {
                        "bbox": [89.1, 660.0, 262.4, 673.2],
                        "spans": [{"bbox": [89.1, 660.0, 262.4, 673.2], "size": 9.9, "color": 0x0, "text": "Unilateral symptoms "}],
                    },
                    {
                        "bbox": [89.1, 672.0, 220.0, 685.2],
                        "spans": [{"bbox": [89.1, 672.0, 220.0, 685.2], "size": 9.9, "color": 0x0, "text": "resting tremor"}],
                    },
                ],
            },
        ]
    }

    class FakePage:
        rect = pymupdf.Rect(0, 0, 595, 842)

        def get_text(self, *_args, **_kwargs):
            return fake_dict

    blocks, preserved = _extract_page_logical_blocks(FakePage(), 0)
    texts = [b["text"] for b in blocks]
    assert texts == [
        "interventions",
        "• Inpatient rehabilitation",
        "– daily therapy sessions",
        "Stage I",
        "Unilateral symptoms resting tremor",
    ], f"Unexpected split texts: {texts}"
    assert len(preserved) == 2
    assert blocks[1]["redact_rects"] == [[45.4, 597.7, 221.9, 617.5]]


def test_cross_block_hanging_indent_merge_and_hyphen_join():
    """Verify hanging-indent continuations split across PyMuPDF blocks merge cleanly with de-hyphenation."""
    fake_dict = {
        "blocks": [
            {
                "type": 0,
                "bbox": [90.0, 750.9, 407.1, 765.0],
                "lines": [
                    {
                        "bbox": [90.0, 750.9, 407.1, 765.0],
                        "spans": [
                            {"bbox": [90.0, 750.9, 96.4, 765.0], "size": 10.6, "color": 0x0, "text": "é"},
                            {"bbox": [96.4, 750.9, 101.2, 765.0], "size": 10.6, "color": 0x0, "text": " "},
                            {"bbox": [101.2, 750.9, 407.1, 765.0], "size": 10.6, "color": 0x0, "text": "may explain the rapid improvement with corticosteroid anti-"},
                        ],
                    }
                ],
            },
            {
                "type": 0,
                "bbox": [101.2, 759.8, 414.2, 773.8],
                "lines": [
                    {
                        "bbox": [101.2, 759.8, 414.2, 773.8],
                        "spans": [
                            {"bbox": [101.2, 759.8, 317.6, 773.8], "size": 10.6, "color": 0x0, "text": "inflammatory agents used during relapses "},
                            {"bbox": [317.6, 763.1, 414.2, 773.0], "size": 7.4, "color": 0xED7D31, "text": "ᶣ墡悉"},
                        ],
                    }
                ],
            },
        ]
    }

    class FakePage:
        rect = pymupdf.Rect(0, 0, 595, 842)

        def get_text(self, *_args, **_kwargs):
            return fake_dict

    blocks, preserved = _extract_page_logical_blocks(FakePage(), 0)
    assert len(blocks) == 1, f"Expected merged block, got {blocks}"
    assert blocks[0]["text"] == "■ may explain the rapid improvement with corticosteroid antiinflammatory agents used during relapses"
    assert blocks[0]["is_single_line"] is False
    assert blocks[0]["align"] == pymupdf.TEXT_ALIGN_LEFT
    assert blocks[0]["redact_rects"] == [
        [90.0, 750.9, 407.1, 765.0],
        [101.2, 759.8, 317.6, 773.8],
    ]
    assert len(preserved) == 1


def test_safe_bottom_and_glyph_fallback():
    """Verify safe_bottom prevents downward textbox overlap and ▪ falls back to ■ when missing."""
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "sb_in.pdf")
        out_pdf = os.path.join(tmp, "sb_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_textbox(pymupdf.Rect(50, 100, 220, 128), "Original multi-line block", fontsize=12)
        p.insert_text((50, 144), "BELOW_LINE_KEEP", fontsize=10, color=(0.93, 0.49, 0.19))
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 100.0, 220.0, 128.0],
                    "redact_rects": [[50.0, 100.0, 220.0, 128.0]],
                    "is_single_line": False,
                    "font_size": 12.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "Original multi-line block",
                }
            ],
            "ocr_regions": [],
            "preserved_rects": {"0": [[50.0, 132.0, 180.0, 146.0]]},
        }
        long_zh = "▪ 這是一段非常長的繁體中文測試文字，用來確認文字框不會向下溢出並覆蓋到下方保留的橘色小字。"
        render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={0: long_zh},
            ocr_translations={},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        out_doc = pymupdf.open(out_pdf)
        p0 = out_doc[0]
        txt = p0.get_text()
        # Every translated span from block 0 must stay above preserved line y0=132.0
        for b in p0.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for ln in b["lines"]:
                for sp in ln["spans"]:
                    if "這是" in sp["text"] or "■" in sp["text"]:
                        assert sp["bbox"][3] <= 133.5, f"Translated span overflowed into below line: {sp}"
        out_doc.close()
        assert "BELOW_LINE_KEEP" in txt
        if os.name == "nt" and os.path.isfile(r"C:\Windows\Fonts\msjh.ttc"):
            assert "■" in txt and "▪" not in txt, f"Expected ▪ -> ■ glyph fallback, got: {txt!r}"


def test_render_preserves_inline_orange_and_renders_tiny_ocr():
    """Verify render_translated_pdf preserves adjacent non-redacted text and renders tiny OCR boxes."""
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "mixed_in.pdf")
        out_pdf = os.path.join(tmp, "mixed_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 100), "Inpatient therapy ", fontsize=14, color=(0, 0, 0))
        p.insert_text((175, 100), "NOTE_KEEP", fontsize=9, color=(0.93, 0.49, 0.19))
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 86.0, 174.0, 105.0],
                    "redact_rects": [[50.0, 86.0, 174.0, 105.0]],
                    "is_single_line": True,
                    "font_size": 14.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "Inpatient therapy",
                }
            ],
            "ocr_regions": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [60.0, 200.0, 130.0, 206.7],
                    "text": "Normal nerve",
                }
            ],
            "preserved_rects": {"0": [[175.0, 90.0, 240.0, 104.0]]},
        }
        render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={0: "住院治療"},
            ocr_translations={0: "正常神經"},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        out_doc = pymupdf.open(out_pdf)
        txt = out_doc[0].get_text()
        out_doc.close()
        assert "住院治療" in txt
        assert "NOTE_KEEP" in txt, f"Adjacent preserved text was redacted! txt={txt!r}"
        assert "正常神經" in txt, f"Tiny OCR label was dropped! txt={txt!r}"


def test_origin_y_extraction_and_single_line_baseline():
    """Verify _extract_page_logical_blocks captures origin_y and render uses it for single-line text."""
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "orig_in.pdf")
        out_pdf = os.path.join(tmp, "orig_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((80, 150), "Original Baseline Text", fontsize=14)
        doc.save(in_pdf)
        doc.close()

        d_in = pymupdf.open(in_pdf)
        blocks, _ = _extract_page_logical_blocks(d_in[0], 0)
        d_in.close()
        assert len(blocks) == 1
        assert "origin_y" in blocks[0]
        assert abs(blocks[0]["origin_y"] - 150.0) < 0.5
        blocks[0]["global_id"] = 0

        manifest = {"total_pages": 1, "native_blocks": blocks, "ocr_regions": [], "preserved_rects": {}}
        render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={0: "原始基線文字"},
            ocr_translations={},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        d_out = pymupdf.open(out_pdf)
        spans = [
            sp
            for b in d_out[0].get_text("dict")["blocks"] if b.get("type") == 0
            for ln in b["lines"]
            for sp in ln["spans"]
            if "原始基線文字" in sp["text"]
        ]
        d_out.close()
        assert len(spans) == 1
        assert abs(spans[0]["origin"][1] - blocks[0]["origin_y"]) < 0.5


def test_layout_pass_cascade_and_l_shape_preserved_clamping():
    """Verify Layout Pass updates placed_rects across stacked blocks and clamps L-shaped preserved notes."""
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "lshape_in.pdf")
        out_pdf = os.path.join(tmp, "lshape_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 112), "First line of merged bullet", fontsize=12)
        p.insert_text((50, 126), "second line", fontsize=12)
        p.insert_text((195, 126), "ORANGE_L_NOTE", fontsize=9, color=(0.93, 0.49, 0.19))
        p.insert_text((50, 146), "Next bullet item", fontsize=12)
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 100.0, 320.0, 130.0],
                    "redact_rects": [[50.0, 100.0, 320.0, 115.0], [50.0, 115.0, 190.0, 130.0]],
                    "is_single_line": False,
                    "font_size": 12.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "First line of merged bullet second line",
                },
                {
                    "global_id": 1,
                    "page_idx": 0,
                    "bbox": [50.0, 134.0, 260.0, 150.0],
                    "redact_rects": [[50.0, 134.0, 260.0, 150.0]],
                    "is_single_line": True,
                    "origin_y": 146.0,
                    "font_size": 12.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "Next bullet item",
                },
            ],
            "ocr_regions": [],
            "preserved_rects": {"0": [[195.0, 116.0, 310.0, 129.0]]},
        }
        render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={
                0: "這是一段較長的合併條列翻譯文字需要自動換行並避開右側橘色註解",
                1: "下一項條列內容",
            },
            ocr_translations={},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        d_out = pymupdf.open(out_pdf)
        txt = d_out[0].get_text()
        b0_spans = [
            sp
            for b in d_out[0].get_text("dict")["blocks"] if b.get("type") == 0
            for ln in b["lines"]
            for sp in ln["spans"]
            if "這是一段" in sp["text"] or "避開右側" in sp["text"]
        ]
        d_out.close()
        assert "ORANGE_L_NOTE" in txt
        assert "下一項條列內容" in txt
        assert b0_spans, "Expected block 0 text to render"
        for sp in b0_spans:
            assert sp["bbox"][2] <= 195.0, f"Block 0 intruded into L-shaped preserved rect: {sp}"


def test_safety_floor_and_ocr_width_scaling_overflows():
    """Verify native safety floor (>= 0.65*fs, no 4pt), OCR width scaling, and overflow reporting."""
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "ov_in.pdf")
        out_pdf = os.path.join(tmp, "ov_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 100), "Short box", fontsize=12)
        p.insert_text((50, 130), "Stopper below", fontsize=12)
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 88.0, 110.0, 106.0],
                    "redact_rects": [[50.0, 88.0, 110.0, 106.0]],
                    "is_single_line": False,
                    "font_size": 12.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "Short box",
                }
            ],
            "ocr_regions": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 200.0, 80.0, 207.0],
                    "text": "Tiny",
                }
            ],
            "preserved_rects": {"0": [[50.0, 107.0, 150.0, 125.0]]},
        }
        res = render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={0: "這是一段必定會超出狹窄方框且受限於安全底線的非常長繁體中文文字內容"},
            ocr_translations={0: "超級無敵長的圖表標籤文字內容"},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        assert res["overflow_count"] == 2, f"Expected 2 overflows (native + ocr), got: {res['overflows']}"
        ov_types = {ov["type"] for ov in res["overflows"]}
        assert ov_types == {"native", "ocr"}

        d_out = pymupdf.open(out_pdf)
        spans = [
            sp
            for b in d_out[0].get_text("dict")["blocks"] if b.get("type") == 0
            for ln in b["lines"]
            for sp in ln["spans"]
        ]
        d_out.close()
        native_spans = [sp for sp in spans if "這是一段" in sp["text"]]
        ocr_spans = [sp for sp in spans if "超級無敵長" in sp["text"]]
        assert native_spans, "Overflowed native text must still be rendered"
        assert min(sp["size"] for sp in native_spans) >= 4.5 - 0.1
        assert max(sp["bbox"][3] for sp in native_spans) <= 107.5, f"Overflowed native text crossed safe_bottom: {native_spans}"
        assert ocr_spans, "Scaled OCR fallback text must still be rendered"
        assert ocr_spans[0]["size"] <= 5.0


def test_plan_textbox_font_first_sub6pt_and_no_center_right_expand():
    """Verify font-first box order, sub-6pt min_fs not enlarged, and non-LEFT not expanding right."""
    doc = pymupdf.open()
    try:
        p = doc.new_page(width=595, height=842)
        # 1) Font-first: 1 line box (w=60, h=15) cannot fit 2 lines at 11.4pt, but expanded box (h=27) CAN at 11.4pt
        rect = pymupdf.Rect(50, 100, 110, 115)
        plan = _plan_textbox_placement(
            p, rect, "ABCDEF GHIJKL", "helv", 12.0, (0, 0, 0), pymupdf.TEXT_ALIGN_LEFT,
            max_expand=12.0, safe_bottom=135.0, safe_right=110.0,
        )
        assert not plan["overflowed"]
        assert plan["rect"].y1 > rect.y1 + 0.5, "Should expand downward at larger font before shrinking"
        assert plan["fontsize"] >= 10.5

        # 2) Sub-6pt font must NEVER be enlarged above original font_size
        tiny_plan = _plan_textbox_placement(
            p, pymupdf.Rect(50, 200, 150, 212), "Tiny text", "helv", 5.0, (0, 0, 0), pymupdf.TEXT_ALIGN_LEFT,
        )
        assert tiny_plan["fontsize"] <= 5.0, f"Sub-6pt font was enlarged: {tiny_plan}"

        # 3) Non-LEFT alignment must NEVER expand rightward into safe_right
        center_plan = _plan_textbox_placement(
            p, pymupdf.Rect(100, 300, 160, 314), "ABCDEF GHIJKL MNOPQR STUV", "helv", 12.0,
            (0, 0, 0), pymupdf.TEXT_ALIGN_CENTER, max_expand=12.0, safe_bottom=330.0, safe_right=184.0,
        )
        assert center_plan["rect"].x1 <= 160.1, f"Centered box expanded right: {center_plan['rect']}"
    finally:
        doc.close()


def test_occupied_l_shape_carving_line_art_and_count_overlaps():
    """Verify L-shape carving against non-preserved occupied blocks, line-art safety, and count_overlaps."""
    # count_overlaps unit check
    ov = count_overlaps(
        {
            0: pymupdf.Rect(10, 10, 100, 50),
            1: pymupdf.Rect(90, 40, 150, 80),
            2: pymupdf.Rect(100.5, 10, 150, 30),  # 0.5pt overlap <= tol=1.0 -> ignored
        },
        tol=1.0,
    )
    assert len(ov) == 1 and ov[0][:2] == (0, 1) and ov[0][2] == 100.0, f"Unexpected overlaps: {ov}"

    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "carve_in.pdf")
        out_pdf = os.path.join(tmp, "carve_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.draw_line((45, 132), (320, 132), color=(0.93, 0.49, 0.19), width=1.5)
        p.insert_text((50, 112), "First line of block", fontsize=12)
        p.insert_text((50, 126), "second line", fontsize=12)
        p.insert_text((195, 126), "KEEP_EMPTY_BLOCK", fontsize=10)
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 100.0, 320.0, 130.0],
                    "redact_rects": [[50.0, 100.0, 320.0, 115.0], [50.0, 115.0, 190.0, 130.0]],
                    "is_single_line": False,
                    "font_size": 12.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "First line of block second line",
                },
                {
                    "global_id": 1,
                    "page_idx": 0,
                    "bbox": [195.0, 116.0, 315.0, 129.0],
                    "redact_rects": [[195.0, 116.0, 315.0, 129.0]],
                    "is_single_line": True,
                    "font_size": 10.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "KEEP_EMPTY_BLOCK",
                },
            ],
            "ocr_regions": [],
            "preserved_rects": {},
        }
        res = render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={
                0: "這是一段必須在左側折行且不能覆蓋右側保留區塊的測試翻譯文字",
                1: "",
            },
            ocr_translations={},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        assert res["overlap_count"] == 0, f"Unexpected overlaps: {res['overlaps']}"
        d_out = pymupdf.open(out_pdf)
        p0 = d_out[0]
        txt = p0.get_text()
        drawings = p0.get_drawings()
        b0_spans = [
            sp
            for b in p0.get_text("dict")["blocks"] if b.get("type") == 0
            for ln in b["lines"]
            for sp in ln["spans"]
            if "這是一段" in sp["text"] or "測試翻譯" in sp["text"]
        ]
        d_out.close()
        assert "KEEP_EMPTY_BLOCK" in txt
        assert len(drawings) >= 1, "Vector line art should be preserved by PDF_REDACT_LINE_ART_NONE"
        assert b0_spans and all(sp["bbox"][2] <= 195.0 for sp in b0_spans), f"Carving failed: {b0_spans}"


def test_l_shape_regression_title_not_crushed_and_upper_strip_fit():
    """Regression: (a) 3-7pt vertical bbox overlap must not crush title/bullets; (b) compact L-shape fits on line 1."""
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "lreg_in.pdf")
        out_pdf = os.path.join(tmp, "lreg_out.pdf")

        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((76, 148), "OT for Neurodegenerative Disease", fontsize=26)
        p.insert_text((135, 166), "Subtitle overlapping by 6.6pt", fontsize=14)
        p.insert_text((68, 584), "Short-term focus on safety and medical", fontsize=12)
        p.insert_text((68, 596), "stability", fontsize=12)
        p.insert_text((162, 596), "ORANGE_NOTE", fontsize=9, color=(0.93, 0.49, 0.19))
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [76.1, 121.2, 518.7, 156.6],
                    "redact_rects": [[76.1, 121.2, 518.7, 156.6]],
                    "is_single_line": True,
                    "origin_y": 148.0,
                    "font_size": 26.6,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_CENTER,
                    "text": "OT for Neurodegenerative Disease",
                },
                {
                    "global_id": 1,
                    "page_idx": 0,
                    "bbox": [135.0, 150.0, 460.0, 170.0],
                    "redact_rects": [[135.0, 150.0, 460.0, 170.0]],
                    "is_single_line": True,
                    "origin_y": 166.0,
                    "font_size": 14.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_CENTER,
                    "text": "Subtitle overlapping by 6.6pt",
                },
                {
                    "global_id": 2,
                    "page_idx": 0,
                    "bbox": [67.7, 571.7, 541.5, 598.6],
                    "redact_rects": [[67.7, 571.7, 541.5, 586.0], [67.7, 586.0, 160.0, 598.6]],
                    "is_single_line": False,
                    "font_size": 12.4,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "Short-term focus on safety and medical stability",
                },
            ],
            "ocr_regions": [],
            "preserved_rects": {"0": [[161.6, 586.1, 361.4, 597.7]]},
        }
        res = render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={
                0: "神經退化性疾病的職能治療",
                1: "副標題內容",
                2: "– 短期內著重有限的安全考量，並以醫療處置穩定症狀",
            },
            ocr_translations={},
            target_lang_code="zh-TW",
            font_style="heiti",
        )
        assert res["overflow_count"] == 0, f"Unexpected overflows: {res['overflows']}"
        assert res["overlap_count"] == 0, f"Baseline 6.6pt title/subtitle overlap should be filtered: {res['overlaps']}"

        d_out = pymupdf.open(out_pdf)
        spans = [
            sp
            for b in d_out[0].get_text("dict")["blocks"] if b.get("type") == 0
            for ln in b["lines"]
            for sp in ln["spans"]
        ]
        d_out.close()
        title_spans = [sp for sp in spans if "神經退化性疾病" in sp["text"]]
        lshape_spans = [sp for sp in spans if "短期內著重" in sp["text"]]
        assert len(title_spans) == 1 and title_spans[0]["size"] >= 24.0, f"Title was crushed: {title_spans}"
        assert len(lshape_spans) == 1, f"Compact L-shape translation should fit on 1 line: {lshape_spans}"
        assert lshape_spans[0]["bbox"][2] > 200.0, f"L-shape block was unnecessarily carved: {lshape_spans}"
        assert lshape_spans[0]["bbox"][3] <= 587.0, f"L-shape line 1 intruded on lower-right note: {lshape_spans}"


def test_expansion_is_free_tight_placed_rect_and_overflow_order():
    """Regression: (c) _expansion_is_free blocks corner collision, (d) rc tightens placed_rect, (e) shrink before breaking safe_bottom."""
    base = pymupdf.Rect(50, 100, 150, 120)
    corner_box = pymupdf.Rect(50, 100, 174, 132)
    corner_ob = pymupdf.Rect(155, 122, 180, 135)
    assert not _expansion_is_free(base, corner_box, [corner_ob])
    assert _expansion_is_free(base, pymupdf.Rect(50, 100, 150, 132), [corner_ob])

    doc = pymupdf.open()
    try:
        p = doc.new_page(width=595, height=842)
        # (c) Corner obstacle blocks boxes[2] (down+right) so placement stays left of corner_ob
        plan_c = _plan_textbox_placement(
            p, base, "Short line", "helv", 12.0, (0, 0, 0), pymupdf.TEXT_ALIGN_LEFT,
            max_expand=12.0, safe_bottom=132.0, safe_right=174.0, occupied=[corner_ob],
        )
        assert plan_c["rect"].x1 <= 150.1 or plan_c["rect"].y1 <= 120.1

        # (d) rc-tightened placed_rect returns unused vertical expansion space
        tall_rect = pymupdf.Rect(50, 200, 250, 250)
        plan_d = _plan_textbox_placement(
            p, tall_rect, "Single line", "helv", 12.0, (0, 0, 0), pymupdf.TEXT_ALIGN_LEFT,
        )
        assert not plan_d["overflowed"]
        assert plan_d["placed_rect"].y1 < tall_rect.y1 - 15.0, f"placed_rect was not tightened: {plan_d}"

        # (e) Overflow shrinks down toward 4.5pt inside safe_bottom BEFORE expanding past safe_bottom
        tight_rect = pymupdf.Rect(50, 300, 120, 320)
        plan_e = _plan_textbox_placement(
            p, tight_rect, "Word " * 14, "helv", 12.0, (0, 0, 0), pymupdf.TEXT_ALIGN_LEFT,
            max_expand=12.0, safe_bottom=320.0, safe_right=120.0,
        )
        assert plan_e["overflowed"] is True
        assert plan_e["rect"].y1 <= 320.1, f"Broke safe_bottom before shrinking to 4.5pt: {plan_e}"
        assert 4.5 - 1e-6 <= plan_e["fontsize"] < 12.0 * 0.65
    finally:
        doc.close()


def test_normalize_id_map_null_and_whitespace_pairs_filter():
    """Regression: JSON null must not become literal 'None', and whitespace-only translations are excluded from pairs."""
    assert _normalize_id_map({"0": None, "1": "ok"}) == {0: "", 1: "ok"}
    assert _normalize_id_map([{"id": 2, "text": None}, {"id": 3, "text": "hi"}]) == {2: "", 3: "hi"}

    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "ws_in.pdf")
        out_pdf = os.path.join(tmp, "ws_out.pdf")
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 100), "Keep me", fontsize=12)
        doc.save(in_pdf)
        doc.close()

        manifest = {
            "total_pages": 1,
            "native_blocks": [
                {
                    "global_id": 0,
                    "page_idx": 0,
                    "bbox": [50.0, 88.0, 140.0, 104.0],
                    "redact_rects": [[50.0, 88.0, 140.0, 104.0]],
                    "is_single_line": True,
                    "font_size": 12.0,
                    "color": [0.0, 0.0, 0.0],
                    "align": pymupdf.TEXT_ALIGN_LEFT,
                    "text": "Keep me",
                }
            ],
            "ocr_regions": [],
            "preserved_rects": {},
        }
        res = render_translated_pdf(
            input_path=in_pdf,
            output_path=out_pdf,
            manifest=manifest,
            native_translations={0: "   "},
            ocr_translations={},
        )
        assert res["translated_blocks"] == 0
        assert res["pairs"] == []


def test_cli_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        in_pdf = os.path.join(tmp, "sample_in.pdf")
        work_dir = os.path.join(tmp, "work")
        trans_dir = os.path.join(work_dir, "translated")
        out_pdf = os.path.join(tmp, "sample_out.pdf")
        bi_pdf = os.path.join(tmp, "sample_bilingual.pdf")
        docx_path = os.path.join(tmp, "sample_compare.docx")

        # Create a 2-page PDF with single-line title, multi-line body, and page 2 text
        doc = pymupdf.open()
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((200, 60), "Clinical Study Report", fontsize=16)
        p1.insert_textbox(
            pymupdf.Rect(50, 100, 420, 220),
            "Patients with Cerebral Palsy (CP) showed improved ROM after CIMT [1].",
            fontsize=12,
        )
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((50, 80), "Conclusion and Future Work", fontsize=14)
        doc.save(in_pdf)
        doc.close()

        # Step 1: Extract with --chunk-pages 1 to verify chunk splitting
        extract_cmd = [
            sys.executable,
            os.path.join(SCRIPTS_DIR, "extract.py"),
            in_pdf,
            "--out-dir", work_dir,
            "--chunk-pages", "1",
            "--no-ocr",
        ]
        res_ext = subprocess.run(extract_cmd, capture_output=True, text=True, check=True)
        assert "chunks: 2" in res_ext.stdout, f"Unexpected extract output: {res_ext.stdout}"

        manifest_path = os.path.join(work_dir, "manifest.json")
        chunks_dir = os.path.join(work_dir, "chunks")
        assert os.path.isfile(manifest_path)
        assert os.path.isfile(os.path.join(chunks_dir, "chunk_001.json"))
        assert os.path.isfile(os.path.join(chunks_dir, "chunk_002.json"))

        # Step 2: Simulate agent translation of each chunk
        os.makedirs(trans_dir, exist_ok=True)
        mock_map = {
            "Clinical Study Report": "臨床研究報告",
            "Patients with Cerebral Palsy (CP) showed improved ROM after CIMT [1].": "腦性麻痺 (CP) 患者在接受 CIMT 治療後，ROM 獲得改善 [1]。",
            "Conclusion and Future Work": "結論與未來展望",
        }
        for fname in sorted(os.listdir(chunks_dir)):
            with open(os.path.join(chunks_dir, fname), "r", encoding="utf-8") as f:
                chunk = json.load(f)
            translated_chunk = {
                "native": {str(item["id"]): mock_map.get(item["text"], item["text"]) for item in chunk["native"]},
                "ocr": {str(item["id"]): mock_map.get(item["text"], item["text"]) for item in chunk["ocr"]},
            }
            with open(os.path.join(trans_dir, fname), "w", encoding="utf-8") as f:
                json.dump(translated_chunk, f, ensure_ascii=False, indent=2)

        # Step 3: Render PDF + bilingual PDF + DOCX
        render_cmd = [
            sys.executable,
            os.path.join(SCRIPTS_DIR, "render.py"),
            in_pdf,
            manifest_path,
            trans_dir,
            out_pdf,
            "--lang", "zh-TW",
            "--font-style", "mingti",
            "--bilingual", bi_pdf,
            "--docx", docx_path,
        ]
        subprocess.run(render_cmd, capture_output=True, text=True, check=True)

        # Verify rendered PDF
        out_doc = pymupdf.open(out_pdf)
        assert len(out_doc) == 2
        p1_text = out_doc[0].get_text()
        p2_text = out_doc[1].get_text()
        out_doc.close()
        assert "臨床研究報告" in p1_text
        assert "腦性麻痺" in p1_text
        assert "Clinical Study Report" not in p1_text
        assert "結論與未來展望" in p2_text

        # Verify bilingual 2-up PDF
        bi_doc = pymupdf.open(bi_pdf)
        assert len(bi_doc) == 2
        assert round(bi_doc[0].rect.width) == 595 * 2
        bi_doc.close()

        # Verify DOCX zip structure and contents
        with zipfile.ZipFile(docx_path, "r") as z:
            doc_xml = z.read("word/document.xml").decode("utf-8")
            assert "臨床研究報告" in doc_xml
            assert "Clinical Study Report" in doc_xml


if __name__ == "__main__":
    test_unit_helpers()
    test_ocr_page_image_regions_no_rect_mutation()
    test_font_spec_and_proportional_metrics()
    test_detect_block_alignment_no_false_center()
    test_block_splitting_bullets_tables_and_orange_annotations()
    test_cross_block_hanging_indent_merge_and_hyphen_join()
    test_safe_bottom_and_glyph_fallback()
    test_render_preserves_inline_orange_and_renders_tiny_ocr()
    test_origin_y_extraction_and_single_line_baseline()
    test_layout_pass_cascade_and_l_shape_preserved_clamping()
    test_safety_floor_and_ocr_width_scaling_overflows()
    test_plan_textbox_font_first_sub6pt_and_no_center_right_expand()
    test_occupied_l_shape_carving_line_art_and_count_overlaps()
    test_l_shape_regression_title_not_crushed_and_upper_strip_fit()
    test_expansion_is_free_tight_placed_rect_and_overflow_order()
    test_normalize_id_map_null_and_whitespace_pairs_filter()
    test_cli_round_trip()
    print("All foliotrans-pdf skill tests passed!")
