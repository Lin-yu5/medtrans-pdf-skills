#!/usr/bin/env python3
"""
Render translated JSON mappings back onto the original PDF with layout preservation,
and optionally export a bilingual comparison PDF or DOCX table.
"""

import argparse
import glob
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from engine import (
    LANGUAGE_CONFIG,
    export_bilingual_pdf,
    export_docx_comparison,
    render_translated_pdf,
)


def _normalize_id_map(raw_map) -> dict:
    """Convert string/int keys or list-of-dicts into {int_id: str_text}."""
    out = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            try:
                out[int(k)] = "" if v is None else str(v)
            except (ValueError, TypeError):
                continue
    elif isinstance(raw_map, list):
        for item in raw_map:
            if isinstance(item, dict) and "id" in item:
                try:
                    raw_t = item.get("text")
                    out[int(item["id"])] = "" if raw_t is None else str(raw_t)
                except (ValueError, TypeError):
                    continue
    return out


def load_translations(source_path: str) -> tuple:
    """Load translations from a single JSON file or a directory of chunk JSONs."""
    native_map = {}
    ocr_map = {}

    if os.path.isdir(source_path):
        files = sorted(glob.glob(os.path.join(source_path, "*.json")))
    elif os.path.isfile(source_path):
        files = [source_path]
    else:
        raise FileNotFoundError(f"Translations path not found: {source_path}")

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            continue
        native_map.update(_normalize_id_map(data.get("native", {})))
        ocr_map.update(_normalize_id_map(data.get("ocr", {})))

    return native_map, ocr_map


def main():
    parser = argparse.ArgumentParser(description="Render translated PDF from manifest and translated JSON(s)")
    parser.add_argument("input_pdf", help="Original input PDF path")
    parser.add_argument("manifest_json", help="manifest.json produced by extract.py")
    parser.add_argument("translations", help="Translated JSON file or directory of chunk JSONs")
    parser.add_argument("output_pdf", help="Output translated PDF path")
    parser.add_argument("--lang", default="zh-TW", choices=sorted(LANGUAGE_CONFIG.keys()), help="Target language code")
    parser.add_argument("--font-style", default="mingti", choices=["mingti", "heiti", "kaiu"], help="CJK font style")
    parser.add_argument("--bilingual", help="Optional path to export side-by-side 2-up bilingual PDF")
    parser.add_argument("--docx", help="Optional path to export 3-column bilingual DOCX table")
    args = parser.parse_args()

    for req_path, label in ((args.input_pdf, "Input PDF"), (args.manifest_json, "Manifest JSON")):
        if not os.path.isfile(req_path):
            print(f"Error: {label} not found: {req_path}", file=sys.stderr)
            sys.exit(1)

    with open(args.manifest_json, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    native_map, ocr_map = load_translations(args.translations)

    result = render_translated_pdf(
        input_path=args.input_pdf,
        output_path=args.output_pdf,
        manifest=manifest,
        native_translations=native_map,
        ocr_translations=ocr_map,
        target_lang_code=args.lang,
        font_style=args.font_style,
    )

    print(
        f"Rendered {result['total_pages']} pages | "
        f"native translated: {result['translated_blocks']} | "
        f"OCR translated: {result['ocr_blocks_translated']} | "
        f"overflows: {result['overflow_count']} | "
        f"overlaps: {result['overlap_count']} -> {result['output_path']}"
    )
    for ov in result.get("overflows", [])[:5]:
        print(f"  [overflow] p{ov['page']} {ov['type']}#{ov['id']}: {ov['text']}")
    for ol in result.get("overlaps", [])[:5]:
        print(f"  [overlap] p{ol['page']} #{ol['a']} vs #{ol['b']} (area={ol['area']})")

    if args.bilingual:
        bi_path = export_bilingual_pdf(args.input_pdf, args.output_pdf, args.bilingual)
        print(f"Bilingual PDF: {bi_path}")

    if args.docx:
        title = os.path.splitext(os.path.basename(args.input_pdf))[0] + " 雙語對照文檔"
        docx_path = export_docx_comparison(title, result["pairs"], args.docx)
        print(f"Bilingual DOCX: {docx_path}")


if __name__ == "__main__":
    main()
