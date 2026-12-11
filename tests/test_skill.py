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
    _extract_page_logical_blocks,
    _resolve_font_spec,
    _resolve_fontname,
    clean_ocr_text,
    detect_block_alignment,
    is_translatable,
    ocr_page_image_regions,
    render_translated_pdf,
)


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

        def get_text(self, _mode):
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

        def get_text(self, _mode):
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
    test_cli_round_trip()
    print("All foliotrans-pdf skill tests passed!")
