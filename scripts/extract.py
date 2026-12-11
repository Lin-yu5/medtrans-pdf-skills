#!/usr/bin/env python3
"""
Extract translatable native text blocks and optional RapidOCR regions from a PDF,
writing manifest.json and paged translation chunks for the agent.
"""

import argparse
import json
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from engine import LANGUAGE_CONFIG, extract_document_data

_URL_DOI_RE = re.compile(r"^(https?://\S+|doi:\s*10\.\S+|www\.\S+)$", re.IGNORECASE)
_TRANSLATABLE_FOR_ZH_RE = re.compile(r"[A-Za-z\u00C0-\u024F]{2,}|[\u3041-\u30ff\uac00-\ud7af]")
_REF_HEADING_RE = re.compile(
    r"^(?:[\dIVXivx•–\-▪■\.\)\s]*)?(references|bibliography|works cited|literature cited)\s*:?$",
    re.IGNORECASE,
)
_POST_REF_HEADING_RE = re.compile(
    r"^(?:[\dIVXivx\.\)\s]*)?(appendix|appendices|acknowledg(?:e)?ments?|supplementary|annex)\b",
    re.IGNORECASE,
)
_REF_CITATION_HINT_RE = re.compile(
    r"\b(?:19|20)\d{2}[a-z]?\b|doi:|isbn|et\s+al\.|vol\.|pp\.",
    re.IGNORECASE,
)


def _should_skip_text(clean_text: str, target_lang: str) -> bool:
    """Return True if block text is a standalone URL/DOI or already in target CJK / non-source script."""
    if not clean_text or _URL_DOI_RE.match(clean_text):
        return True
    if target_lang in ("zh-TW", "zh-CN") and not _TRANSLATABLE_FOR_ZH_RE.search(clean_text):
        return True
    return False


def build_chunks(
    manifest: dict,
    chunk_pages: int,
    target_lang: str = "zh-TW",
    include_references: bool = False,
) -> list:
    """Pre-filter, deduplicate, and group native and OCR items into compact page-range chunks."""
    total_pages = manifest["total_pages"]
    native_blocks = manifest["native_blocks"]
    ocr_regions = manifest["ocr_regions"]

    seen_native = {}
    dedup_native = {}
    emitted_native_ids = set()
    skipped_native = 0
    skipped_references = 0
    in_references = False
    ref_heading_fs = 14.0

    ordered_native = sorted(
        native_blocks,
        key=lambda b: (b["page_idx"], b["bbox"][1], b["bbox"][0], b["global_id"]),
    )
    for b in ordered_native:
        gid = b["global_id"]
        clean = b["text"].strip()

        if not include_references:
            if _REF_HEADING_RE.match(clean):
                in_references = True
                ref_heading_fs = float(b.get("font_size", 14.0))
            elif in_references:
                fs = float(b.get("font_size", 12.0))
                is_post_ref_heading = (
                    len(clean) <= 80
                    and not _URL_DOI_RE.match(clean)
                    and not _REF_CITATION_HINT_RE.search(clean)
                    and (
                        fs >= max(ref_heading_fs - 1.0, 15.0)
                        or bool(_POST_REF_HEADING_RE.match(clean))
                    )
                )
                if is_post_ref_heading:
                    in_references = False
                elif clean in seen_native:
                    dedup_native[str(gid)] = seen_native[clean]
                    continue
                else:
                    skipped_references += 1
                    continue

        if _should_skip_text(clean, target_lang):
            skipped_native += 1
            continue

        if clean in seen_native:
            dedup_native[str(gid)] = seen_native[clean]
        else:
            seen_native[clean] = gid
            emitted_native_ids.add(gid)

    seen_ocr = {}
    dedup_ocr = {}
    emitted_ocr_ids = set()
    skipped_ocr = 0

    for r in ocr_regions:
        gid = r["global_id"]
        clean = r["text"].strip()
        if _should_skip_text(clean, target_lang):
            skipped_ocr += 1
            continue
        if clean in seen_ocr:
            dedup_ocr[str(gid)] = seen_ocr[clean]
        else:
            seen_ocr[clean] = gid
            emitted_ocr_ids.add(gid)

    manifest["dedup_native"] = dedup_native
    manifest["dedup_ocr"] = dedup_ocr
    manifest["filter_stats"] = {
        "skipped_native": skipped_native,
        "skipped_references": skipped_references,
        "skipped_ocr": skipped_ocr,
        "dedup_native": len(dedup_native),
        "dedup_ocr": len(dedup_ocr),
    }

    chunks = []
    for start_idx in range(0, max(total_pages, 1), chunk_pages):
        end_idx = min(start_idx + chunk_pages - 1, total_pages - 1)
        native_items = {
            str(b["global_id"]): b["text"]
            for b in native_blocks
            if start_idx <= b["page_idx"] <= end_idx and b["global_id"] in emitted_native_ids
        }
        ocr_items = {
            str(r["global_id"]): r["text"]
            for r in ocr_regions
            if start_idx <= r["page_idx"] <= end_idx and r["global_id"] in emitted_ocr_ids
        }
        if native_items or ocr_items:
            chunks.append({
                "chunk_index": len(chunks) + 1,
                "page_range": [start_idx + 1, end_idx + 1],
                "native": native_items,
                "ocr": ocr_items,
            })
    return chunks


prepare_chunks = build_chunks


def main():
    parser = argparse.ArgumentParser(description="Extract PDF text & OCR regions for MedTrans PDF skill")
    parser.add_argument("input_pdf", help="Path to input PDF")
    parser.add_argument("--out-dir", default="medtrans_work", help="Output directory for manifest and chunks")
    parser.add_argument("--chunk-pages", type=int, default=15, help="Max pages per translation chunk (default: 15)")
    parser.add_argument("--lang", default="zh-TW", choices=sorted(LANGUAGE_CONFIG.keys()), help="Target language code (default: zh-TW)")
    parser.add_argument("--include-references", action="store_true", help="Include References / Bibliography citation entries in chunks")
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

    chunks = build_chunks(
        manifest,
        max(1, args.chunk_pages),
        target_lang=args.lang,
        include_references=args.include_references,
    )

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    for chunk in chunks:
        chunk_path = os.path.join(chunks_dir, f"chunk_{chunk['chunk_index']:03d}.json")
        with open(chunk_path, "w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False, separators=(",", ":"))

    emitted_native = sum(len(c["native"]) for c in chunks)
    emitted_ocr = sum(len(c["ocr"]) for c in chunks)
    stats = manifest["filter_stats"]
    skipped_nat_total = stats["skipped_native"] + stats["skipped_references"]

    print(
        f"Extracted {manifest['total_pages']} pages | "
        f"native blocks: {len(manifest['native_blocks'])} "
        f"(chunked: {emitted_native}, dedup: {stats['dedup_native']}, skipped: {skipped_nat_total}) | "
        f"OCR regions: {len(manifest['ocr_regions'])} "
        f"(chunked: {emitted_ocr}, dedup: {stats['dedup_ocr']}, skipped: {stats['skipped_ocr']}, "
        f"OCR available: {manifest['ocr_available']}) | "
        f"chunks: {len(chunks)}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Chunks dir: {chunks_dir}")


if __name__ == "__main__":
    main()
