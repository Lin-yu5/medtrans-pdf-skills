"""
Pure local PDF layout analysis, RapidOCR extraction, redaction rendering,
and bilingual export engine (no external LLM API dependencies).
"""

import os
import re
import zipfile
import xml.sax.saxutils as saxutils
import concurrent.futures
import pymupdf

LANGUAGE_CONFIG = {
    "zh-TW": {"name": "繁體中文", "font": "china-ts", "desc": "Traditional Chinese"},
    "zh-CN": {"name": "簡體中文", "font": "china-ss", "desc": "Simplified Chinese"},
    "en": {"name": "英文", "font": "helv", "desc": "English"},
    "ja": {"name": "日文", "font": "japan", "desc": "Japanese"},
    "ko": {"name": "韓文", "font": "korea", "desc": "Korean"},
    "es": {"name": "西班牙文", "font": "helv", "desc": "Spanish"},
    "fr": {"name": "法文", "font": "helv", "desc": "French"},
    "de": {"name": "德文", "font": "helv", "desc": "German"},
}

FONT_STYLE_MAP = {
    "mingti": "china-ts",
    "heiti": "china-ss",
    "kaiu": "china-ts",
}

_OCR_ENGINE = None
_TEXT_DICT_NO_IMAGES = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES


def get_ocr_engine():
    """Lazy-initialize RapidOCR engine singleton; return None if unavailable."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _OCR_ENGINE = RapidOCR()
        except ImportError:
            _OCR_ENGINE = False
    return _OCR_ENGINE if _OCR_ENGINE is not False else None


def is_translatable(text: str) -> bool:
    """Return True if text segment contains translatable content."""
    clean = text.strip()
    if len(clean) <= 1:
        return False
    if re.fullmatch(r"[\d\.\,\-\:\/\s\(\)\[\]\%\$\#\@\+\=\*]+", clean):
        return False
    return True


def clean_ocr_text(text: str) -> str:
    """Clean obvious non-text OCR line artifacts."""
    t = text.strip()
    if re.fullmatch(r"[\-_=\.\|/\\~]{2,}", t):
        return ""
    return t


def analyze_pdf_pages(doc: pymupdf.Document) -> list:
    """Return per-page metadata with page_type in {'text', 'scan', 'mixed', 'empty'}."""
    pages_meta = []
    for idx, page in enumerate(doc):
        td = page.get_text("dict", flags=_TEXT_DICT_NO_IMAGES)
        text_count = 0
        for block in td.get("blocks", []):
            if block.get("type") == 0:
                lines = block.get("lines", [])
                raw = " ".join("".join(s.get("text", "") for s in ln.get("spans", [])) for ln in lines).strip()
                if raw and is_translatable(raw):
                    text_count += 1
        img_count = len(page.get_image_info())

        if text_count > 0 and img_count > 0:
            ptype = "mixed"
        elif text_count > 0:
            ptype = "text"
        elif img_count > 0:
            ptype = "scan"
        else:
            ptype = "empty"

        pages_meta.append({
            "page_num": idx + 1,
            "width": round(page.rect.width),
            "height": round(page.rect.height),
            "text_blocks": text_count,
            "img_blocks": img_count,
            "page_type": ptype,
        })
    return pages_meta


def ocr_page_image_regions(page: pymupdf.Page, min_confidence: float = 0.55) -> list:
    """Run RapidOCR on a PDF page and return non-native text regions in PDF coordinates."""
    ocr_engine = get_ocr_engine()
    if ocr_engine is None:
        return []

    try:
        dpi = 150
        scale = 72.0 / dpi
        pix = page.get_pixmap(dpi=dpi)
        ocr_res = ocr_engine(pix.tobytes("png"))
        ocr_result = ocr_res[0] if ocr_res and isinstance(ocr_res, (list, tuple)) else None
        if not ocr_result:
            return []
    except Exception as exc:
        print(f"RapidOCR warning on page {page.number + 1}: {exc}")
        return []

    td = page.get_text("dict", flags=_TEXT_DICT_NO_IMAGES)
    existing_rects = [pymupdf.Rect(b["bbox"]) for b in td.get("blocks", []) if b.get("type") == 0]

    detected = []
    for item in ocr_result:
        box, text, score_raw = item
        try:
            score = float(score_raw)
        except (ValueError, TypeError):
            score = 0.0

        if score < min_confidence:
            continue

        clean_t = clean_ocr_text(text)
        if not clean_t or not is_translatable(clean_t):
            continue

        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        ocr_rect = pymupdf.Rect(min(xs) * scale, min(ys) * scale, max(xs) * scale, max(ys) * scale)
        ocr_area = ocr_rect.get_area()
        if not ocr_rect.is_valid or ocr_rect.is_empty or ocr_area <= 0:
            continue

        overlaps_native = any(
            (inter := pymupdf.Rect(ocr_rect).intersect(erec)).is_valid and inter.get_area() > 0.5 * ocr_area
            for erec in existing_rects
        )
        if overlaps_native:
            continue

        detected.append({
            "bbox": [ocr_rect.x0, ocr_rect.y0, ocr_rect.x1, ocr_rect.y1],
            "text": clean_t,
            "confidence": score,
        })
    return detected


def detect_block_alignment(block: dict, page_width) -> int:
    """Detect text alignment (LEFT/CENTER/RIGHT) from block geometry and line spans."""
    if hasattr(page_width, "width"):
        page_width = page_width.width
    page_width = float(page_width)
    bbox = block.get("bbox", (0, 0, 0, 0))
    bw = bbox[2] - bbox[0]
    lines = block.get("lines", [])

    block_text = block.get("text")
    if block_text is None:
        block_text = " ".join(
            "".join(s.get("text", "") for s in ln.get("spans", []))
            for ln in lines
        )
    stripped = (block_text or "").lstrip()
    starts_with_list_marker = bool(
        stripped.startswith(("•", "–", "-", "*", "\x87", "Ă", "▪", "■", "", "▸", "é ", "¾ "))
        or re.match(r"^\d+[.)]\s", stripped)
    )
    first_fs = block.get("font_size")
    if first_fs is None:
        first_fs = 12.0
        for ln in lines:
            if ln.get("spans"):
                first_fs = float(ln["spans"][0].get("size", 12.0))
                break
    max_center_ratio = 0.85 if float(first_fs) >= 18.0 else 0.65
    allow_center = not starts_with_list_marker and bw < page_width * max_center_ratio

    if len(lines) >= 2:
        l_x0s = [ln["bbox"][0] for ln in lines]
        l_x1s = [ln["bbox"][2] for ln in lines]
        l_centers = [(ln["bbox"][0] + ln["bbox"][2]) / 2.0 for ln in lines]

        x0_var = max(l_x0s) - min(l_x0s)
        x1_var = max(l_x1s) - min(l_x1s)
        center_var = max(l_centers) - min(l_centers)

        if allow_center and center_var <= 6.0 and x0_var > 8.0:
            return pymupdf.TEXT_ALIGN_CENTER
        if x1_var <= 6.0 and x0_var > 8.0:
            return pymupdf.TEXT_ALIGN_RIGHT
        if x0_var <= 6.0:
            return pymupdf.TEXT_ALIGN_LEFT

    if bw < page_width * 0.85:
        left_margin = bbox[0]
        right_margin = page_width - bbox[2]
        block_center = (bbox[0] + bbox[2]) / 2.0
        page_center = page_width / 2.0

        if allow_center and abs(block_center - page_center) < 20.0 and abs(left_margin - right_margin) < 25.0:
            return pymupdf.TEXT_ALIGN_CENTER
        if right_margin < 60.0 and left_margin > right_margin * 2.0:
            return pymupdf.TEXT_ALIGN_RIGHT

    return pymupdf.TEXT_ALIGN_LEFT


def sample_background_and_text_color(pix: pymupdf.Pixmap, rect: pymupdf.Rect, page_rect: pymupdf.Rect):
    """Sample perimeter pixels around an OCR rect and pick high-contrast text color."""
    if not pix or pix.width == 0 or pix.height == 0:
        return (1.0, 1.0, 1.0), (0.1, 0.1, 0.1)
    try:
        scale_x = pix.width / page_rect.width
        scale_y = pix.height / page_rect.height
        px0 = max(0, min(pix.width - 1, int(rect.x0 * scale_x)))
        py0 = max(0, min(pix.height - 1, int(rect.y0 * scale_y)))
        px1 = max(0, min(pix.width - 1, int(rect.x1 * scale_x)))
        py1 = max(0, min(pix.height - 1, int(rect.y1 * scale_y)))

        samples = []
        step_x = max(1, (px1 - px0) // 8)
        step_y = max(1, (py1 - py0) // 8)

        for x in range(px0, px1 + 1, step_x):
            samples.append(pix.pixel(x, max(0, py0 - 1)))
            samples.append(pix.pixel(x, min(pix.height - 1, py1 + 1)))
        for y in range(py0, py1 + 1, step_y):
            samples.append(pix.pixel(max(0, px0 - 1), y))
            samples.append(pix.pixel(min(pix.width - 1, px1 + 1), y))

        if samples:
            r_vals = [s[0] if isinstance(s, (list, tuple)) else s for s in samples]
            g_vals = [s[1] if isinstance(s, (list, tuple)) and len(s) > 1 else r for s, r in zip(samples, r_vals)]
            b_vals = [s[2] if isinstance(s, (list, tuple)) and len(s) > 2 else r for s, r in zip(samples, r_vals)]

            n = len(samples) * 255.0
            r_avg = max(0.0, min(1.0, sum(r_vals) / n))
            g_avg = max(0.0, min(1.0, sum(g_vals) / n))
            b_avg = max(0.0, min(1.0, sum(b_vals) / n))

            luminance = 0.299 * r_avg + 0.587 * g_avg + 0.114 * b_avg
            c_white = 1.0 / (luminance + 0.05)
            c_dark = (luminance + 0.05) / 0.15
            text_col = (0.95, 0.95, 0.95) if c_white > c_dark else (0.1, 0.1, 0.1)
            return (r_avg, g_avg, b_avg), text_col
    except Exception:
        pass
    return (1.0, 1.0, 1.0), (0.1, 0.1, 0.1)


def _extract_rgb_color(raw_color) -> list:
    """Normalize PyMuPDF span color to [r, g, b] in 0..1."""
    if isinstance(raw_color, int):
        return [
            (raw_color >> 16 & 0xFF) / 255.0,
            (raw_color >> 8 & 0xFF) / 255.0,
            (raw_color & 0xFF) / 255.0,
        ]
    if isinstance(raw_color, (list, tuple)) and len(raw_color) == 3:
        return [float(c) for c in raw_color]
    return [0.0, 0.0, 0.0]


def _normalize_bullet_prefix(text: str) -> str:
    """Normalize PDF custom bullet glyph prefixes at line start."""
    s = text.lstrip()
    lead_ws = text[:len(text) - len(s)]
    if s.startswith("\x87"):
        rest = s[1:].lstrip()
        return f"{lead_ws}• {rest}".rstrip() if rest else f"{lead_ws}•"
    for prefix, repl in (("Ă", "–"), ("é", "■"), ("¾", "■")):
        if s == prefix:
            return f"{lead_ws}{repl}"
        if s.startswith(prefix + " "):
            rest = s[len(prefix) + 1:].lstrip()
            return f"{lead_ws}{repl} {rest}".rstrip() if rest else f"{lead_ws}{repl}"
    return text


def _starts_with_bullet_marker(text: str) -> bool:
    """Return True if line text begins with a bullet or numbered list marker."""
    s = text.lstrip()
    return bool(
        s.startswith(("•", "–", "▪", "■", "", "▸", "\x87", "- ", "* "))
        or re.match(r"^\d+[.)]\s", s)
    )


def _split_line_into_runs(line: dict) -> list:
    """Split a PyMuPDF text line into visual/column span runs."""
    spans = [s for s in line.get("spans", []) if s.get("text")]
    if not spans:
        return []

    non_ws_spans = [s for s in spans if s["text"].strip()]
    if not non_ws_spans:
        return []

    primary_span = max(non_ws_spans, key=lambda s: (round(float(s.get("size", 10.0)), 1), -s["bbox"][0]))
    primary_color = primary_span.get("color", 0)
    primary_fs = float(primary_span.get("size", 10.0))

    raw_runs = []
    cur_spans = [spans[0]]
    for sp in spans[1:]:
        prev = cur_spans[-1]
        max_fs = max(float(sp.get("size", 10.0)), float(prev.get("size", 10.0)), 1.0)
        gap = sp["bbox"][0] - prev["bbox"][2]
        color_changed = sp.get("color", 0) != prev.get("color", 0)
        size_diff = (
            abs(float(sp.get("size", 10.0)) - primary_fs) > 1.0
            or abs(float(prev.get("size", 10.0)) - primary_fs) > 1.0
        )
        cur_non_ascii = any(ord(c) > 127 for c in sp["text"])
        prev_non_ascii = any(ord(c) > 127 for c in "".join(x["text"] for x in cur_spans))

        if gap > max_fs * 2.0 or (color_changed and (size_diff or cur_non_ascii != prev_non_ascii)):
            raw_runs.append(cur_spans)
            cur_spans = [sp]
        else:
            cur_spans.append(sp)
    raw_runs.append(cur_spans)

    runs = []
    has_multi_color = len({s.get("color", 0) for s in non_ws_spans}) > 1
    for r_spans in raw_runs:
        raw_t = "".join(s.get("text", "") for s in r_spans).strip()
        if not raw_t:
            continue
        content_spans = [s for s in r_spans if s.get("text", "").strip()] or r_spans
        bbox = [
            float(min(s["bbox"][0] for s in content_spans)),
            float(min(s["bbox"][1] for s in content_spans)),
            float(max(s["bbox"][2] for s in content_spans)),
            float(max(s["bbox"][3] for s in content_spans)),
        ]
        first_c = content_spans[0]
        run_color = first_c.get("color", 0)
        run_fs = float(first_c.get("size", 10.0))
        norm_t = _normalize_bullet_prefix(raw_t)
        is_secondary_non_ascii = (
            has_multi_color
            and run_color != primary_color
            and not re.search(r"[A-Za-z]{2,}", norm_t)
        )
        runs.append({
            "bbox": bbox,
            "text": norm_t,
            "font_size": run_fs,
            "color": run_color,
            "is_excluded_annotation": is_secondary_non_ascii,
            "spans": content_spans,
        })
    return runs


def _extract_page_logical_blocks(page: pymupdf.Page, page_idx: int) -> tuple:
    """Split PyMuPDF blocks on bullet/indent/style/table boundaries and preserve inline annotations."""
    text_dict = page.get_text("dict", flags=_TEXT_DICT_NO_IMAGES)
    logical_blocks = []
    preserved_rects = []

    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines = block.get("lines", [])
        if not lines:
            continue

        included_runs = []
        for ln in lines:
            for run in _split_line_into_runs(ln):
                if run["is_excluded_annotation"]:
                    preserved_rects.append(run["bbox"])
                else:
                    included_runs.append(run)

        if not included_runs:
            continue

        groups = []
        cur_group = [included_runs[0]]
        for run in included_runs[1:]:
            prev = cur_group[-1]
            max_fs = max(run["font_size"], prev["font_size"], 1.0)
            same_row = abs(run["bbox"][1] - prev["bbox"][1]) <= max_fs * 0.5
            row_gap = run["bbox"][0] - prev["bbox"][2]

            should_split = (
                _starts_with_bullet_marker(run["text"])
                or abs(run["font_size"] - prev["font_size"]) > 1.5
                or run["color"] != prev["color"]
                or (same_row and row_gap > max_fs * 1.5)
                or (not same_row and run["bbox"][0] < prev["bbox"][0] - 6.0)
            )
            if should_split:
                groups.append(cur_group)
                cur_group = [run]
            else:
                cur_group.append(run)
        groups.append(cur_group)

        for grp in groups:
            raw_text = " ".join(r["text"] for r in grp).strip()
            if not raw_text or not is_translatable(raw_text):
                continue
            union_bbox = [
                float(min(r["bbox"][0] for r in grp)),
                float(min(r["bbox"][1] for r in grp)),
                float(max(r["bbox"][2] for r in grp)),
                float(max(r["bbox"][3] for r in grp)),
            ]
            redact_rects = [list(r["bbox"]) for r in grp]
            synth_block = {
                "bbox": union_bbox,
                "text": raw_text,
                "font_size": float(grp[0]["font_size"]),
                "lines": [{"bbox": r["bbox"], "spans": r["spans"]} for r in grp],
            }
            first_span = grp[0]["spans"][0] if grp[0].get("spans") else {}
            origin = first_span.get("origin")
            block_entry = {
                "page_idx": page_idx,
                "bbox": union_bbox,
                "redact_rects": redact_rects,
                "is_single_line": len(grp) == 1,
                "font_size": float(grp[0]["font_size"]),
                "color": _extract_rgb_color(grp[0]["color"]),
                "align": detect_block_alignment(synth_block, page.rect.width),
                "text": raw_text,
            }
            if isinstance(origin, (list, tuple)) and len(origin) >= 2:
                block_entry["origin_y"] = float(origin[1])
            logical_blocks.append(block_entry)

    # Merge consecutive hanging-indent continuation blocks split across PyMuPDF blocks
    merged_blocks = []
    for nxt in logical_blocks:
        if not merged_blocks:
            merged_blocks.append(nxt)
            continue
        cur = merged_blocks[-1]
        v_gap = nxt["bbox"][1] - cur["bbox"][3]
        dx0 = nxt["bbox"][0] - cur["bbox"][0]
        h_overlap = nxt["bbox"][0] < cur["bbox"][2] and cur["bbox"][0] < nxt["bbox"][2]
        is_short_heading = cur["font_size"] >= 18.0 and cur["align"] == pymupdf.TEXT_ALIGN_CENTER

        can_merge = (
            not is_short_heading
            and not _starts_with_bullet_marker(nxt["text"])
            and abs(nxt["font_size"] - cur["font_size"]) <= 1.0
            and nxt["color"] == cur["color"]
            and (-cur["font_size"] * 0.6 <= v_gap <= cur["font_size"] * 0.55)
            and (-2.0 <= dx0 <= 24.0)
            and h_overlap
        )
        if can_merge:
            if cur["text"].endswith("-") and nxt["text"][:1].islower():
                cur["text"] = cur["text"][:-1] + nxt["text"]
            else:
                cur["text"] = f"{cur['text']} {nxt['text']}"
            cur["bbox"] = [
                min(cur["bbox"][0], nxt["bbox"][0]),
                min(cur["bbox"][1], nxt["bbox"][1]),
                max(cur["bbox"][2], nxt["bbox"][2]),
                max(cur["bbox"][3], nxt["bbox"][3]),
            ]
            cur["redact_rects"].extend(nxt["redact_rects"])
            cur["is_single_line"] = False
            if _starts_with_bullet_marker(cur["text"]):
                cur["align"] = pymupdf.TEXT_ALIGN_LEFT
        else:
            merged_blocks.append(nxt)

    return merged_blocks, preserved_rects


def extract_document_data(input_path: str, enable_ocr: bool = True, min_confidence: float = 0.55) -> dict:
    """Extract Phase 1 native blocks and optional Phase 2 OCR regions into a manifest dict."""
    doc = pymupdf.open(input_path)
    if doc.is_encrypted:
        doc.close()
        raise ValueError("此 PDF 文件受密碼保護，無法進行翻譯處理。")

    try:
        total_pages = len(doc)
        pages_meta = analyze_pdf_pages(doc)

        native_blocks = []
        preserved_rects_by_page = {}
        for page_idx in range(total_pages):
            page_blocks, page_preserved = _extract_page_logical_blocks(doc[page_idx], page_idx)
            for b in page_blocks:
                b["global_id"] = len(native_blocks)
                native_blocks.append(b)
            if page_preserved:
                preserved_rects_by_page[str(page_idx)] = page_preserved

        ocr_regions = []
        ocr_available = get_ocr_engine() is not None
        img_page_indices = [idx for idx in range(total_pages) if pages_meta[idx]["img_blocks"] > 0]

        if enable_ocr and ocr_available and img_page_indices:
            page_results = {}
            ocr_workers = min(3, len(img_page_indices)) if len(img_page_indices) > 1 else 1
            if ocr_workers > 1:
                def _scan_page_worker(p_idx):
                    sub_doc = pymupdf.open(input_path)
                    try:
                        return p_idx, ocr_page_image_regions(sub_doc[p_idx], min_confidence=min_confidence)
                    finally:
                        sub_doc.close()

                with concurrent.futures.ThreadPoolExecutor(max_workers=ocr_workers) as executor:
                    for p_idx, regs in executor.map(_scan_page_worker, img_page_indices):
                        page_results[p_idx] = regs
            else:
                for p_idx in img_page_indices:
                    page_results[p_idx] = ocr_page_image_regions(doc[p_idx], min_confidence=min_confidence)

            for p_idx in img_page_indices:
                for reg in page_results.get(p_idx, []):
                    ocr_regions.append({
                        "global_id": len(ocr_regions),
                        "page_idx": p_idx,
                        "bbox": [float(v) for v in reg["bbox"]],
                        "text": reg["text"],
                    })

        return {
            "input_path": os.path.abspath(input_path),
            "total_pages": total_pages,
            "ocr_enabled": bool(enable_ocr),
            "ocr_available": ocr_available,
            "pages_meta": pages_meta,
            "native_blocks": native_blocks,
            "ocr_regions": ocr_regions,
            "preserved_rects": preserved_rects_by_page,
        }
    finally:
        doc.close()


def _resolve_fontname(target_lang_code: str, font_style: str) -> str:
    """Resolve PyMuPDF fontname for the target language and style."""
    lang_info = LANGUAGE_CONFIG.get(target_lang_code, LANGUAGE_CONFIG["zh-TW"])
    if target_lang_code in ("zh-TW", "zh-CN") and font_style in FONT_STYLE_MAP:
        return FONT_STYLE_MAP[font_style]
    return lang_info["font"]


def _resolve_font_spec(target_lang_code: str, font_style: str) -> tuple:
    """Resolve (fontname, fontfile) using a proportional system CJK font when available."""
    fallback = _resolve_fontname(target_lang_code, font_style)
    if os.name == "nt":
        fonts_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        candidates = {
            ("zh-TW", "heiti"): ("f_msjh", os.path.join(fonts_dir, "msjh.ttc")),
            ("zh-TW", "mingti"): ("f_mingliu", os.path.join(fonts_dir, "mingliu.ttc")),
            ("zh-TW", "kaiu"): ("f_kaiu", os.path.join(fonts_dir, "kaiu.ttf")),
            ("zh-CN", "heiti"): ("f_msyh", os.path.join(fonts_dir, "msyh.ttc")),
            ("zh-CN", "mingti"): ("f_simsun", os.path.join(fonts_dir, "simsun.ttc")),
            ("zh-CN", "kaiu"): ("f_simkai", os.path.join(fonts_dir, "simkai.ttf")),
        }
        entry = candidates.get((target_lang_code, font_style))
        if entry and os.path.isfile(entry[1]):
            return entry[0], entry[1]
    return fallback, None


def _measure_text_length(text: str, fontname: str, fontsize: float, font_obj=None) -> float:
    """Measure rendered horizontal advance of text for either embedded or built-in fonts."""
    if font_obj is not None:
        return float(font_obj.text_length(text, fontsize=fontsize))
    return float(pymupdf.get_text_length(text, fontname=fontname, fontsize=fontsize))


def _clamp_redact_rect(
    rect: pymupdf.Rect,
    page_rect: pymupdf.Rect,
    non_redacted_rects: list,
    pad: float = 1.5,
) -> pymupdf.Rect:
    """Pad redaction rect while clamping away from adjacent preserved/non-redacted spans."""
    rx0 = max(0.0, rect.x0 - pad)
    ry0 = max(0.0, rect.y0 - pad)
    rx1 = min(page_rect.width, rect.x1 + pad)
    ry1 = min(page_rect.height, rect.y1 + pad)

    for nr in non_redacted_rects:
        if nr.x1 <= rx0 or nr.x0 >= rx1 or nr.y1 <= ry0 or nr.y0 >= ry1:
            continue
        h_overlap = max(0.0, min(rect.x1, nr.x1) - max(rect.x0, nr.x0))
        v_overlap = max(0.0, min(rect.y1, nr.y1) - max(rect.y0, nr.y0))
        if nr.x0 >= rect.x1 - 3.0 and v_overlap >= h_overlap and nr.x0 - 0.3 > rx0 + 1.0:
            rx1 = min(rx1, nr.x0 - 0.3)
        elif nr.x1 <= rect.x0 + 3.0 and v_overlap >= h_overlap and nr.x1 + 0.3 < rx1 - 1.0:
            rx0 = max(rx0, nr.x1 + 0.3)
        elif nr.y0 >= rect.y1 - 6.0 and nr.y0 > rect.y0 + 2.0 and nr.y0 - 0.3 > ry0 + 1.0:
            ry1 = min(ry1, nr.y0 - 0.3)
        elif nr.y1 <= rect.y0 + 6.0 and nr.y1 < rect.y1 - 2.0 and nr.y1 + 0.3 < ry1 - 1.0:
            ry0 = max(ry0, nr.y1 + 0.3)

    return pymupdf.Rect(rx0, ry0, max(rx0 + 0.5, rx1), max(ry0 + 0.5, ry1))


def _sanitize_font_glyphs(text: str, font_obj) -> str:
    """Replace bullet glyphs absent from the embedded font (e.g. ▪ in msjh.ttc) with supported equivalents."""
    if font_obj is None:
        return text
    for bad_ch, repl_ch in (("▪", "■"), ("▸", "•"), ("◦", "•")):
        if bad_ch in text and not font_obj.has_glyph(ord(bad_ch)):
            text = text.replace(bad_ch, repl_ch)
    return text


def _expansion_is_free(base: pymupdf.Rect, box: pymupdf.Rect, occupied: list, inset: float = 0.8) -> bool:
    """Return True iff the newly added bottom/right strips of box beyond base do not collide with occupied."""
    if not occupied:
        return True
    strips = []
    if box.y1 > base.y1 + 0.5:
        strips.append(pymupdf.Rect(box.x0, base.y1, box.x1, box.y1))
    if box.x1 > base.x1 + 0.5:
        strips.append(pymupdf.Rect(base.x1, box.y0, box.x1, base.y1))
    for strip in strips:
        if not strip.is_valid or strip.is_empty:
            continue
        for ob in occupied:
            inter = pymupdf.Rect(strip).intersect(ob)
            if inter.is_valid and inter.width > inset and inter.height > inset:
                return False
    return True


def _plan_textbox_placement(
    page,
    rect: pymupdf.Rect,
    text: str,
    fontname: str,
    font_size: float,
    color: tuple,
    align: int,
    max_expand: float = 12.0,
    safe_bottom: float = None,
    safe_right: float = None,
    occupied: list = None,
) -> dict:
    """Plan textbox placement font-size-first across progressively larger obstacle-free boxes."""
    min_fs = min(font_size, max(font_size * 0.65, 6.0))
    page_bottom = page.rect.height - 12.0
    occ = occupied or []

    def _try_fit(box: pymupdf.Rect, fs_try: float) -> float:
        shape = page.new_shape()
        return shape.insert_textbox(
            box, text, fontsize=fs_try, fontname=fontname, color=color, align=align, lineheight=1.08
        )

    def _tight_rect(box: pymupdf.Rect, fs_used: float, rc: float) -> pymupdf.Rect:
        if rc < 0:
            return pymupdf.Rect(box)
        used_bottom = box.y1 - rc
        return pymupdf.Rect(
            box.x0,
            box.y0,
            box.x1,
            min(box.y1, max(rect.y0 + fs_used, used_bottom + 0.5)),
        )

    exp_limit = rect.y1 + max_expand
    if safe_bottom is not None:
        exp_limit = min(exp_limit, max(rect.y1, safe_bottom))
    exp_bottom = min(page_bottom, exp_limit)

    boxes = [pymupdf.Rect(rect)]
    if exp_bottom > rect.y1 + 0.5:
        cand_down = pymupdf.Rect(rect.x0, rect.y0, rect.x1, exp_bottom)
        if _expansion_is_free(rect, cand_down, occ):
            boxes.append(cand_down)
    if safe_right is not None and safe_right > rect.x1 + 2.0 and align == pymupdf.TEXT_ALIGN_LEFT:
        cand_both = pymupdf.Rect(rect.x0, rect.y0, safe_right, exp_bottom)
        if _expansion_is_free(rect, cand_both, occ):
            boxes.append(cand_both)
        elif exp_bottom > rect.y1 + 0.5:
            cand_right = pymupdf.Rect(rect.x0, rect.y0, safe_right, rect.y1)
            if _expansion_is_free(rect, cand_right, occ):
                boxes.append(cand_right)

    # Font-size-first, small-to-large box preference
    cur_fs = max(font_size * 0.95, min_fs)
    while True:
        for box in boxes:
            rc = _try_fit(box, cur_fs)
            if rc >= 0:
                return {
                    "kind": "textbox",
                    "rect": pymupdf.Rect(box),
                    "placed_rect": _tight_rect(box, cur_fs, rc),
                    "text": text,
                    "fontsize": cur_fs,
                    "color": color,
                    "align": align,
                    "overflowed": False,
                }
        if cur_fs <= min_fs + 1e-6:
            break
        cur_fs = max(min_fs, cur_fs - 0.5)

    # Overflow stage 1: shrink font down to min(min_fs, 4.5) inside safe boxes BEFORE breaking safe_bottom
    floor_fs = min(min_fs, 4.5)
    try_fs = min_fs - 0.5
    while try_fs >= floor_fs - 1e-6:
        for box in boxes:
            rc = _try_fit(box, try_fs)
            if rc >= 0:
                return {
                    "kind": "textbox",
                    "rect": pymupdf.Rect(box),
                    "placed_rect": _tight_rect(box, try_fs, rc),
                    "text": text,
                    "fontsize": try_fs,
                    "color": color,
                    "align": align,
                    "overflowed": True,
                }
        try_fs -= 0.5

    # Overflow stage 2: still doesn't fit at floor_fs inside safe boxes -> expand downward past safe_bottom
    big = pymupdf.Rect(boxes[-1])
    rc = _try_fit(big, floor_fs)
    while big.y1 < page_bottom and rc < 0:
        big.y1 = min(big.y1 + 4.0, page_bottom)
        rc = _try_fit(big, floor_fs)

    return {
        "kind": "textbox",
        "rect": big,
        "placed_rect": _tight_rect(big, floor_fs, rc),
        "text": text,
        "fontsize": floor_fs,
        "color": color,
        "align": align,
        "overflowed": True,
    }


def _commit_plan(page, p_item: dict, fontname: str):
    """Commit a pre-planned text or textbox placement onto page."""
    if p_item["kind"] == "text":
        page.insert_text(
            p_item["point"],
            p_item["text"],
            fontsize=p_item["fontsize"],
            fontname=fontname,
            color=p_item["color"],
        )
        return
    sh = page.new_shape()
    rc = sh.insert_textbox(
        p_item["rect"],
        p_item["text"],
        fontsize=p_item["fontsize"],
        fontname=fontname,
        color=p_item["color"],
        align=p_item["align"],
        lineheight=1.08,
    )
    if rc >= 0:
        sh.commit()
    else:
        print(f"Render warning: insert_textbox returned {rc} for rect={p_item['rect']}")
        page.insert_text(
            (p_item["rect"].x0, p_item["rect"].y0 + p_item["fontsize"]),
            p_item["text"],
            fontsize=p_item["fontsize"],
            fontname=fontname,
            color=p_item["color"],
        )


def count_overlaps(placed_rects: dict, tol: float = 1.0) -> list:
    """Return pairwise overlapping (id_a, id_b, area) tuples from placed_rects exceeding tol."""
    items = list(placed_rects.items())
    found = []
    for idx in range(len(items)):
        id_a, ra = items[idx]
        for jdx in range(idx + 1, len(items)):
            id_b, rb = items[jdx]
            inter = pymupdf.Rect(ra).intersect(rb)
            if inter.is_valid and inter.width > tol and inter.height > tol:
                found.append((id_a, id_b, round(inter.get_area(), 1)))
    return found


def _expand_dedup_map(translations: dict, dedup_map: dict) -> dict:
    """Copy representative translations to deduplicated IDs without mutating caller input."""
    expanded = {}
    for k, v in (translations or {}).items():
        try:
            expanded[int(k)] = v
        except (ValueError, TypeError):
            expanded[k] = v
    for dup_k, rep_id in (dedup_map or {}).items():
        try:
            dup_int = int(dup_k)
            rep_int = int(rep_id)
        except (ValueError, TypeError):
            continue
        if dup_int not in expanded and rep_int in expanded:
            expanded[dup_int] = expanded[rep_int]
    return expanded


def render_translated_pdf(
    input_path: str,
    output_path: str,
    manifest: dict,
    native_translations: dict,
    ocr_translations: dict,
    target_lang_code: str = "zh-TW",
    font_style: str = "mingti",
) -> dict:
    """Render translated native blocks and OCR overlays onto input_path and save output_path."""
    native_translations = _expand_dedup_map(native_translations, manifest.get("dedup_native"))
    ocr_translations = _expand_dedup_map(ocr_translations, manifest.get("dedup_ocr"))

    fontname, fontfile = _resolve_font_spec(target_lang_code, font_style)
    font_obj = None
    if fontfile:
        try:
            font_obj = pymupdf.Font(fontfile=fontfile)
        except Exception:
            fontname = _resolve_fontname(target_lang_code, font_style)
            fontfile = None
            font_obj = None

    doc = pymupdf.open(input_path)
    total_pages = len(doc)

    native_blocks = manifest.get("native_blocks", [])
    ocr_regions = manifest.get("ocr_regions", [])
    preserved_rects_map = manifest.get("preserved_rects", {})
    total_blocks_translated = 0
    total_ocr_translated = 0
    overflows = []
    overlaps = []
    registered_font_pages = set()

    def _ensure_page_font(page_obj, page_index: int):
        if fontfile and page_index not in registered_font_pages:
            page_obj.insert_font(fontname=fontname, fontfile=fontfile)
            registered_font_pages.add(page_index)

    try:
        # Phase 1: Native text layer layout planning -> redaction -> commit
        page_to_blocks = {}
        for b in native_blocks:
            page_to_blocks.setdefault(b["page_idx"], []).append(b)

        pad = 1.5
        for p_idx, page_blocks in page_to_blocks.items():
            if p_idx < 0 or p_idx >= total_pages:
                continue
            page = doc[p_idx]

            image_rects = []
            for info in page.get_image_info():
                ir = pymupdf.Rect(info["bbox"])
                if ir.width < page.rect.width * 0.85 or ir.height < page.rect.height * 0.85:
                    image_rects.append(ir)

            preserved_rects = [pymupdf.Rect(r) for r in preserved_rects_map.get(str(p_idx), [])]
            non_redacted_rects = list(preserved_rects)
            for b in page_blocks:
                val = native_translations.get(b["global_id"])
                if not val or not str(val).strip():
                    for r_box in b.get("redact_rects", [b["bbox"]]):
                        non_redacted_rects.append(pymupdf.Rect(r_box))

            translated_blocks = sorted(
                [
                    b for b in page_blocks
                    if native_translations.get(b["global_id"]) and str(native_translations.get(b["global_id"])).strip()
                ],
                key=lambda b: (b["bbox"][1], b["bbox"][0]),
            )

            # Pass 1: Virtual layout pass (no shape.commit)
            if translated_blocks:
                _ensure_page_font(page, p_idx)
            orig_rects = {b["global_id"]: pymupdf.Rect(b["bbox"]) for b in translated_blocks}
            placed_rects = {gid: pymupdf.Rect(r) for gid, r in orig_rects.items()}
            placements = []

            for b in translated_blocks:
                gid = b["global_id"]
                translated = _sanitize_font_glyphs(str(native_translations[gid]), font_obj)
                bbox = b["bbox"]
                orig_rect = orig_rects[gid]
                write_rect = pymupdf.Rect(orig_rect)
                fs = float(b["font_size"])
                color = tuple(b["color"])
                align = b.get("align", pymupdf.TEXT_ALIGN_LEFT)

                block_img_obstacles = [
                    ir for ir in image_rects
                    if not (
                        ir.x0 - 1.0 <= orig_rect.x0
                        and ir.y0 - 1.0 <= orig_rect.y0
                        and ir.x1 + 1.0 >= orig_rect.x1
                        and ir.y1 + 1.0 >= orig_rect.y1
                    )
                ]
                occupied = non_redacted_rects + block_img_obstacles + [
                    r for oid, r in placed_rects.items() if oid != gid
                ]

                # Separate obstacles with real vertical overlap into upper vs lower-right (L-shape)
                upper_carve_x1 = write_rect.x1
                lower_right_obs = []
                for ob in occupied:
                    v_ov = min(write_rect.y1, ob.y1) - max(write_rect.y0, ob.y0)
                    min_h = min(write_rect.height, ob.height)
                    if (
                        min_h > 0
                        and v_ov >= min_h * 0.45
                        and ob.x0 > write_rect.x0 + fs * 2.5
                        and ob.x0 < write_rect.x1
                    ):
                        if not b.get("is_single_line", False) and ob.y0 >= write_rect.y0 + fs * 0.85:
                            lower_right_obs.append(ob)
                        else:
                            upper_carve_x1 = min(upper_carve_x1, max(write_rect.x0 + 20.0, ob.x0 - 2.0))
                write_rect.x1 = upper_carve_x1

                placed = False
                if lower_right_obs:
                    min_lower_y0 = min(ob.y0 for ob in lower_right_obs)
                    upper_strip = pymupdf.Rect(write_rect.x0, write_rect.y0, write_rect.x1, min_lower_y0 - 1.0)
                    # Ensure upper_strip itself does not contain any other obstacle (e.g. a left-side note)
                    strip_blocked = any(
                        min(upper_strip.y1, ob.y1) - max(upper_strip.y0, ob.y0) >= min(upper_strip.height, ob.height) * 0.45
                        and min(upper_strip.x1, ob.x1) - max(upper_strip.x0, ob.x0) > 2.0
                        for ob in occupied
                        if min(upper_strip.height, ob.height) > 0
                    )
                    if upper_strip.height >= fs * 0.85 and not strip_blocked:
                        # First try single-line placement in upper full-width strip (avoids CJK font ascender+descender height rejection on 1-line strips)
                        strip_w = max(upper_strip.width, 20.0)
                        text_w = _measure_text_length(translated, fontname, fs, font_obj=font_obj)
                        min_upper_fs = max(min(fs, max(fs * 0.65, 6.0)), fs * 0.85)
                        if text_w <= strip_w:
                            u_fs, u_w = fs, text_w
                        else:
                            u_fs = fs * (strip_w / text_w) * 0.96
                            u_w = (
                                _measure_text_length(translated, fontname, u_fs, font_obj=font_obj)
                                if u_fs >= min_upper_fs
                                else None
                            )
                        if u_w is not None and "\n" not in translated:
                            if align == pymupdf.TEXT_ALIGN_CENTER:
                                u_x = max(upper_strip.x0, (upper_strip.x0 + upper_strip.x1 - u_w) / 2.0)
                            elif align == pymupdf.TEXT_ALIGN_RIGHT:
                                u_x = max(upper_strip.x0, upper_strip.x1 - u_w)
                            else:
                                u_x = upper_strip.x0
                            u_base_y = min(upper_strip.y0 + u_fs * 0.95, min_lower_y0 - 1.5)
                            placements.append({
                                "kind": "text",
                                "point": (u_x, u_base_y),
                                "text": translated,
                                "fontsize": u_fs,
                                "color": color,
                            })
                            placed_rects[gid] = pymupdf.Rect(
                                u_x,
                                upper_strip.y0,
                                u_x + u_w,
                                min(min_lower_y0 - 1.0, upper_strip.y0 + u_fs * 1.15),
                            )
                            placed = True
                        else:
                            upper_plan = _plan_textbox_placement(
                                page, upper_strip, translated, fontname, fs, color, align,
                                max_expand=0.0, safe_bottom=upper_strip.y1, safe_right=None,
                                occupied=occupied,
                            )
                            if not upper_plan.get("overflowed") and upper_plan["fontsize"] >= min_upper_fs - 1e-6:
                                placements.append(upper_plan)
                                placed_rects[gid] = upper_plan.get("placed_rect", upper_plan["rect"])
                                placed = True
                    if not placed:
                        for ob in lower_right_obs:
                            if ob.x0 < write_rect.x1:
                                write_rect.x1 = max(write_rect.x0 + 20.0, ob.x0 - 2.0)

                if not placed:
                    safe_bottom = page.rect.height - 12.0
                    safe_right = min(page.rect.width - 12.0, write_rect.x1 + 24.0)
                    for ob in occupied:
                        if ob.x0 < write_rect.x1 and ob.x1 > write_rect.x0 and ob.y0 >= write_rect.y1 - 6.0 and ob.y0 > write_rect.y0 + 4.0:
                            safe_bottom = min(safe_bottom, ob.y0 - 1.0)
                        if ob.y0 < write_rect.y1 and ob.y1 > write_rect.y0 and ob.x0 >= write_rect.x1 - 2.0 and ob.x0 > write_rect.x0 + 4.0:
                            safe_right = min(safe_right, ob.x0 - 2.0)

                    if b.get("is_single_line", False):
                        eff_right = (
                            max(write_rect.x1, safe_right)
                            if align == pymupdf.TEXT_ALIGN_LEFT
                            else write_rect.x1
                        )
                        max_w = max(eff_right - write_rect.x0, 20.0)
                        text_w = _measure_text_length(translated, fontname, fs, font_obj=font_obj)
                        min_single_fs = min(fs, max(fs * 0.65, 6.0))
                        if text_w <= max_w:
                            use_fs, use_w = fs, text_w
                        else:
                            use_fs = fs * (max_w / text_w) * 0.96
                            use_w = (
                                _measure_text_length(translated, fontname, use_fs, font_obj=font_obj)
                                if use_fs >= min_single_fs
                                else None
                            )

                        if use_w is not None:
                            if align == pymupdf.TEXT_ALIGN_CENTER:
                                insert_x = max(write_rect.x0, (write_rect.x0 + write_rect.x1 - use_w) / 2.0)
                            elif align == pymupdf.TEXT_ALIGN_RIGHT:
                                insert_x = max(write_rect.x0, write_rect.x1 - use_w)
                            else:
                                insert_x = write_rect.x0
                            baseline_y = b.get("origin_y")
                            if baseline_y is None:
                                baseline_y = bbox[3] - max(1.5, fs * 0.18)
                            placements.append({
                                "kind": "text",
                                "point": (insert_x, baseline_y),
                                "text": translated,
                                "fontsize": use_fs,
                                "color": color,
                            })
                            placed_rects[gid] = pymupdf.Rect(
                                insert_x,
                                write_rect.y0,
                                insert_x + use_w,
                                write_rect.y1,
                            )
                            placed = True

                    if not placed:
                        plan = _plan_textbox_placement(
                            page, write_rect, translated, fontname, fs, color, align,
                            max_expand=12.0, safe_bottom=safe_bottom, safe_right=safe_right,
                            occupied=occupied,
                        )
                        placements.append(plan)
                        placed_rects[gid] = plan.get("placed_rect", plan["rect"])
                        if plan.get("overflowed"):
                            overflows.append({
                                "page": p_idx + 1,
                                "id": gid,
                                "type": "native",
                                "text": translated[:40],
                            })

            def _ov_area(ra: pymupdf.Rect, rb: pymupdf.Rect, tol: float = 0.0) -> float:
                inter = pymupdf.Rect(ra).intersect(rb)
                if inter.is_valid and inter.width > tol and inter.height > tol:
                    return inter.get_area()
                return 0.0

            for id_a, id_b, area in count_overlaps(placed_rects, tol=1.0):
                base_area = _ov_area(orig_rects[id_a], orig_rects[id_b], tol=0.0)
                if base_area == 0.0 or area > base_area + 2.0:
                    overlaps.append({"page": p_idx + 1, "a": id_a, "b": id_b, "area": area})

            for b in translated_blocks:
                gid = b["global_id"]
                pr = placed_rects[gid]
                orig_r = orig_rects[gid]
                for idx_nr, nr in enumerate(non_redacted_rects):
                    area = _ov_area(pr, nr, tol=1.0)
                    if area > 0.0:
                        base_area = _ov_area(orig_r, nr, tol=0.0)
                        if base_area == 0.0 or area > base_area + 2.0:
                            overlaps.append({"page": p_idx + 1, "a": gid, "b": f"preserved_{idx_nr}", "area": round(area, 1)})
                for idx_im, ir in enumerate(image_rects):
                    if (
                        ir.x0 - 1.0 <= orig_r.x0
                        and ir.y0 - 1.0 <= orig_r.y0
                        and ir.x1 + 1.0 >= orig_r.x1
                        and ir.y1 + 1.0 >= orig_r.y1
                    ):
                        continue
                    area = _ov_area(pr, ir, tol=1.0)
                    if area > 0.0:
                        base_area = _ov_area(orig_r, ir, tol=0.0)
                        if base_area == 0.0 or area > base_area + 2.0:
                            overlaps.append({"page": p_idx + 1, "a": gid, "b": f"image_{idx_im}", "area": round(area, 1)})

            # Pass 2: Apply redactions once, re-register font if needed, then commit placements
            if translated_blocks:
                for b in translated_blocks:
                    for r_box in b.get("redact_rects", [b["bbox"]]):
                        padded_rect = _clamp_redact_rect(pymupdf.Rect(r_box), page.rect, non_redacted_rects, pad=pad)
                        page.add_redact_annot(padded_rect, fill=False)
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_NONE,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                )
                registered_font_pages.discard(p_idx)

            if placements:
                _ensure_page_font(page, p_idx)
            for p_item in placements:
                _commit_plan(page, p_item, fontname)
                total_blocks_translated += 1

        # Phase 2: OCR image-region overlays
        page_to_ocr = {}
        for r in ocr_regions:
            if ocr_translations.get(r["global_id"]):
                page_to_ocr.setdefault(r["page_idx"], []).append(r)

        for p_idx, regions in page_to_ocr.items():
            if p_idx < 0 or p_idx >= total_pages:
                continue
            page = doc[p_idx]
            page_pix = page.get_pixmap(dpi=150)
            for reg in regions:
                trans_text = ocr_translations.get(reg["global_id"])
                if not trans_text or not str(trans_text).strip():
                    continue
                rect = pymupdf.Rect(reg["bbox"])
                if not rect.is_valid or rect.is_empty or rect.is_infinite or rect.get_area() <= 0:
                    continue
                _ensure_page_font(page, p_idx)
                trans_text = _sanitize_font_glyphs(str(trans_text), font_obj)
                bg_col, text_col = sample_background_and_text_color(page_pix, rect, page.rect)

                pad_ocr = 1.5
                padded_rect = pymupdf.Rect(
                    max(0.0, rect.x0 - pad_ocr),
                    max(0.0, rect.y0 - pad_ocr),
                    min(page.rect.width, rect.x1 + pad_ocr),
                    min(page.rect.height, rect.y1 + pad_ocr),
                )
                shape = page.new_shape()
                shape.draw_rect(padded_rect)
                shape.finish(color=bg_col, fill=bg_col, fill_opacity=1.0)
                shape.commit()

                fs = max(min((rect.y1 - rect.y0) * 0.75, 14.0), 6.0)
                placed = False
                for box_try in (rect, padded_rect):
                    for try_fs in (fs, max(fs * 0.8, 5.0), 4.5, 4.0):
                        shape_text = page.new_shape()
                        if shape_text.insert_textbox(box_try, trans_text, fontsize=try_fs, fontname=fontname, color=text_col) >= 0:
                            shape_text.commit()
                            placed = True
                            break
                    if placed:
                        break
                if not placed:
                    fallback_fs = max(min(rect.height * 0.75, fs, 12.0), 3.0)
                    avail_w = max(padded_rect.width, rect.width)
                    text_w = _measure_text_length(trans_text, fontname, fallback_fs, font_obj=font_obj)
                    if text_w > avail_w and avail_w > 4.0:
                        fallback_fs = max(fallback_fs * (avail_w / text_w) * 0.96, 3.0)
                        text_w = _measure_text_length(trans_text, fontname, fallback_fs, font_obj=font_obj)
                    if text_w > avail_w * 1.15:
                        overflows.append({
                            "page": p_idx + 1,
                            "id": reg["global_id"],
                            "type": "ocr",
                            "text": trans_text[:40],
                        })
                    page.insert_text((padded_rect.x0 + 0.5, rect.y1 - 1.5), trans_text, fontsize=fallback_fs, fontname=fontname, color=text_col)
                total_ocr_translated += 1

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        if fontfile and registered_font_pages:
            try:
                doc.subset_fonts()
            except Exception:
                pass
        doc.save(output_path, garbage=4, deflate=True)

        pairs = []
        for b in native_blocks:
            t = native_translations.get(b["global_id"])
            if t and str(t).strip():
                pairs.append({"page": b["page_idx"] + 1, "source": b["text"], "target": str(t)})
        for r in ocr_regions:
            t = ocr_translations.get(r["global_id"])
            if t and str(t).strip():
                pairs.append({"page": r["page_idx"] + 1, "source": r["text"], "target": str(t)})
        pairs.sort(key=lambda x: x["page"])

        return {
            "total_pages": total_pages,
            "translated_blocks": total_blocks_translated,
            "ocr_blocks_translated": total_ocr_translated,
            "total_translated": total_blocks_translated + total_ocr_translated,
            "overflows": overflows,
            "overflow_count": len(overflows),
            "overlaps": overlaps,
            "overlap_count": len(overlaps),
            "pairs": pairs,
            "output_path": output_path,
        }
    finally:
        doc.close()


def export_bilingual_pdf(input_pdf_path: str, translated_pdf_path: str, output_path: str) -> str:
    """Create a side-by-side 2-up bilingual comparison PDF."""
    if not os.path.exists(input_pdf_path):
        raise FileNotFoundError(f"Original PDF not found: {input_pdf_path}")
    if not os.path.exists(translated_pdf_path):
        raise FileNotFoundError(f"Translated PDF not found: {translated_pdf_path}")

    orig_doc = pymupdf.open(input_pdf_path)
    trans_doc = pymupdf.open(translated_pdf_path)
    bilingual_doc = pymupdf.open()

    try:
        for i in range(min(len(orig_doc), len(trans_doc))):
            p_orig = orig_doc[i]
            p_trans = trans_doc[i]
            w1, h1 = p_orig.rect.width, p_orig.rect.height
            w2, h2 = p_trans.rect.width, p_trans.rect.height
            new_page = bilingual_doc.new_page(width=w1 + w2, height=max(h1, h2))
            new_page.show_pdf_page(pymupdf.Rect(0, 0, w1, h1), orig_doc, i)
            new_page.show_pdf_page(pymupdf.Rect(w1, 0, w1 + w2, h2), trans_doc, i)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        bilingual_doc.save(output_path, garbage=4, deflate=True)
        return output_path
    finally:
        bilingual_doc.close()
        orig_doc.close()
        trans_doc.close()


def export_docx_comparison(title: str, pairs: list, output_path: str) -> str:
    """Generate a 3-column bilingual comparison .docx using stdlib zipfile."""
    def escape(s):
        clean = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", str(s or ""))
        return saxutils.escape(clean)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-officedocument.package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )

    table_rows = ["""
      <w:tr>
        <w:tc><w:tcPr><w:tcW w:w="1200" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="2563EB"/></w:tcPr>
          <w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:color w:val="FFFFFF"/></w:rPr><w:t>頁碼</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:tcW w:w="4400" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="2563EB"/></w:tcPr>
          <w:p><w:r><w:rPr><w:b/><w:color w:val="FFFFFF"/></w:rPr><w:t>原文 (Source Text)</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:tcW w:w="4400" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="2563EB"/></w:tcPr>
          <w:p><w:r><w:rPr><w:b/><w:color w:val="FFFFFF"/></w:rPr><w:t>譯文 (Translated Text)</w:t></w:r></w:p></w:tc>
      </w:tr>"""]

    for p in pairs:
        page_val = escape(p.get("page", ""))
        src_val = escape(p.get("source", "")).replace("\n", "<w:br/>")
        tgt_val = escape(p.get("target", "")).replace("\n", "<w:br/>")
        table_rows.append(f"""
      <w:tr>
        <w:tc><w:tcPr><w:tcW w:w="1200" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>
          <w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:color w:val="666666"/></w:rPr><w:t>第 {page_val} 頁</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:tcW w:w="4400" w:type="dxa"/></w:tcPr><w:p><w:r><w:t>{src_val}</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:tcW w:w="4400" w:type="dxa"/></w:tcPr><w:p><w:r><w:rPr><w:b/></w:rPr><w:t>{tgt_val}</w:t></w:r></w:p></w:tc>
      </w:tr>""")

    doc_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:jc w:val="center"/></w:pPr>
      <w:r><w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="1E3A8A"/></w:rPr><w:t>{escape(title)}</w:t></w:r></w:p>
    <w:p><w:pPr><w:jc w:val="center"/></w:pPr>
      <w:r><w:rPr><w:color w:val="64748B"/><w:sz w:val="20"/></w:rPr><w:t>MedTrans PDF - Bilingual Comparison Export</w:t></w:r></w:p>
    <w:p><w:r><w:t></w:t></w:r></w:p>
    <w:tbl>
      <w:tblPr><w:tblW w:w="10000" w:type="dxa"/>
        <w:tblBorders>
          <w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
          <w:left w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
          <w:bottom w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
          <w:right w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
          <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>
          <w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>
        </w:tblBorders>
      </w:tblPr>
      {"".join(table_rows)}
    </w:tbl>
  </w:body>
</w:document>"""

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", doc_xml)
    return output_path
