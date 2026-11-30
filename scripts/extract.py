#!/usr/bin/env python3
"""
Extract translatable native text blocks and optional RapidOCR regions from a PDF,
writing manifest.json and paged translation chunks for the agent.
"""

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from engine import extract_document_data


def build_chunks(manifest: dict, chunk_pages: int) -> list:
    """Group native and OCR items into page-range chunks."""
    total_pages = manifest["total_pages"]
    native_blocks = manifest["native_blocks"]
    ocr_regions = manifest["ocr_regions"]
    chunks = []

    for start_idx in range(0, max(total_pages, 1), chunk_pages):
        end_idx = min(start_idx + chunk_pages - 1, total_pages - 1)
        native_items = [
            {"id": b["global_id"], "page": b["page_idx"] + 1, "text": b["text"]}
            for b in native_blocks
            if start_idx <= b["page_idx"] <= end_idx
        ]
        ocr_items = [
            {"id": r["global_id"], "page": r["page_idx"] + 1, "text": r["text"]}
            for r in ocr_regions
            if start_idx <= r["page_idx"] <= end_idx
        ]
        if native_items or ocr_items:
            chunks.append({
                "chunk_index": len(chunks) + 1,
                "page_range": [start_idx + 1, end_idx + 1],
                "native": native_items,
                "ocr": ocr_items,
            })
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Extract PDF text & OCR regions for FolioTrans skill")
    parser.add_argument("input_pdf", help="Path to input PDF")
    parser.add_argument("--out-dir", default="foliotrans_work", help="Output directory for manifest and chunks")
    parser.add_argument("--chunk-pages", type=int, default=15, help="Max pages per translation chunk (default: 15)")
    parser.add_argument("--no-ocr", action="store_true", help="Skip Phase 2 RapidOCR image/scan recognition")
    parser.add_argument("--min-confidence", type=float, default=0.55, help="Minimum RapidOCR confidence (default: 0.55)")
    args = parser.parse_args()

    if not os.path.isfile(args.input_pdf):
        print(f"Error: input PDF not found: {args.input_pdf}", file=sys.stderr)
        sys.exit(1)

    manifest = extract_document_data(
        args.input_pdf,
        enable_ocr=not args.no_ocr,
        min_confidence=args.min_confidence,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    chunks_dir = os.path.join(args.out_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    chunks = build_chunks(manifest, max(1, args.chunk_pages))
    for chunk in chunks:
        chunk_path = os.path.join(chunks_dir, f"chunk_{chunk['chunk_index']:03d}.json")
        with open(chunk_path, "w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False, indent=2)

    print(
        f"Extracted {manifest['total_pages']} pages | "
        f"native blocks: {len(manifest['native_blocks'])} | "
        f"OCR regions: {len(manifest['ocr_regions'])} (OCR available: {manifest['ocr_available']}) | "
        f"chunks: {len(chunks)}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Chunks dir: {chunks_dir}")


if __name__ == "__main__":
    main()
