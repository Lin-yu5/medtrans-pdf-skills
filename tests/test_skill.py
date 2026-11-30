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

import pymupdf

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from engine import _resolve_fontname, clean_ocr_text, is_translatable


def test_unit_helpers():
    assert is_translatable("Cerebral Palsy")
    assert not is_translatable("12345")
    assert not is_translatable("A")
    assert clean_ocr_text("----") == ""
    assert clean_ocr_text("  GMFCS Level I  ") == "GMFCS Level I"
    assert _resolve_fontname("zh-TW", "mingti") == "china-ts"
    assert _resolve_fontname("zh-TW", "heiti") == "china-ss"
    assert _resolve_fontname("en", "mingti") == "helv"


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
    test_cli_round_trip()
    print("All foliotrans-pdf skill tests passed!")
