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
        td = page.get_text("dict")
        text_count = 0
        img_count = 0
        for block in td.get("blocks", []):
            if block.get("type") == 0:
                lines = block.get("lines", [])
                raw = " ".join("".join(s.get("text", "") for s in ln.get("spans", [])) for ln in lines).strip()
                if raw and is_translatable(raw):
                    text_count += 1
            elif block.get("type") == 1:
                img_count += 1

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

    td = page.get_text("dict")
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

        overlaps_native = any(
            (inter := ocr_rect.intersect(erec)).is_valid and inter.get_area() > 0.5 * ocr_rect.get_area()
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

    if len(lines) >= 2:
        l_x0s = [ln["bbox"][0] for ln in lines]
        l_x1s = [ln["bbox"][2] for ln in lines]
        l_centers = [(ln["bbox"][0] + ln["bbox"][2]) / 2.0 for ln in lines]

        x0_var = max(l_x0s) - min(l_x0s)
        x1_var = max(l_x1s) - min(l_x1s)
        center_var = max(l_centers) - min(l_centers)

        if center_var <= 6.0 and x0_var > 8.0:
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

        if abs(block_center - page_center) < 20.0 and abs(left_margin - right_margin) < 25.0:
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
        for page_idx in range(total_pages):
            page = doc[page_idx]
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                lines = block.get("lines", [])
                if not lines:
                    continue

                raw_text = " ".join("".join(s.get("text", "") for s in ln.get("spans", [])) for ln in lines).strip()
                if not raw_text or not is_translatable(raw_text):
                    continue

                first_span = lines[0]["spans"][0] if lines[0].get("spans") else {}
                native_blocks.append({
                    "global_id": len(native_blocks),
                    "page_idx": page_idx,
                    "bbox": [float(v) for v in block["bbox"]],
                    "is_single_line": len(lines) == 1,
                    "font_size": float(first_span.get("size", 10.0)),
                    "color": _extract_rgb_color(first_span.get("color", 0)),
                    "align": detect_block_alignment(block, page.rect.width),
                    "text": raw_text,
                })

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
        }
    finally:
        doc.close()


def _resolve_fontname(target_lang_code: str, font_style: str) -> str:
    """Resolve PyMuPDF fontname for the target language and style."""
    lang_info = LANGUAGE_CONFIG.get(target_lang_code, LANGUAGE_CONFIG["zh-TW"])
    if target_lang_code in ("zh-TW", "zh-CN") and font_style in FONT_STYLE_MAP:
        return FONT_STYLE_MAP[font_style]
    return lang_info["font"]


def _fit_textbox_with_headroom(page, rect, text, fontname, font_size, color, align, max_expand=60.0):
    """Fit multi-line text inside rect by shrinking font, expanding downward if still clipped."""
    cur_fs = font_size * 0.95
    min_fs = max(font_size * 0.55, 4.5)
    while cur_fs >= min_fs:
        shape = page.new_shape()
        if shape.insert_textbox(rect, text, fontsize=cur_fs, fontname=fontname, color=color, align=align) >= 0:
            shape.commit()
            return
        cur_fs -= 0.5

    exp_bottom = min(page.rect.height - 12.0, rect.y1 + max_expand)
    exp_rect = pymupdf.Rect(rect.x0, rect.y0, rect.x1, exp_bottom)
    shape = page.new_shape()
    if shape.insert_textbox(exp_rect, text, fontsize=min_fs, fontname=fontname, color=color, align=align) < 0:
        shape = page.new_shape()
        shape.insert_textbox(exp_rect, text, fontsize=4.0, fontname=fontname, color=color, align=align)
    shape.commit()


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
    fontname = _resolve_fontname(target_lang_code, font_style)
    doc = pymupdf.open(input_path)
    total_pages = len(doc)

    native_blocks = manifest.get("native_blocks", [])
    ocr_regions = manifest.get("ocr_regions", [])
    total_blocks_translated = 0
    total_ocr_translated = 0

    try:
        # Phase 1: Native text layer redaction & re-insertion
        page_to_blocks = {}
        for b in native_blocks:
            page_to_blocks.setdefault(b["page_idx"], []).append(b)

        pad = 1.5
        for p_idx, page_blocks in page_to_blocks.items():
            if p_idx < 0 or p_idx >= total_pages:
                continue
            page = doc[p_idx]
            for b in page_blocks:
                val = native_translations.get(b["global_id"])
                if val and str(val).strip():
                    bx0, by0, bx1, by1 = b["bbox"]
                    padded_rect = pymupdf.Rect(
                        max(0.0, bx0 - pad),
                        max(0.0, by0 - pad),
                        min(page.rect.width, bx1 + pad),
                        min(page.rect.height, by1 + pad),
                    )
                    page.add_redact_annot(padded_rect, fill=False)
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)

            for b in page_blocks:
                translated = native_translations.get(b["global_id"])
                if not translated or not str(translated).strip():
                    continue
                bbox = b["bbox"]
                rect = pymupdf.Rect(bbox)
                fs = float(b["font_size"])
                color = tuple(b["color"])
                align = b.get("align", pymupdf.TEXT_ALIGN_LEFT)
                max_w = max(bbox[2] - bbox[0], 20.0)

                if b.get("is_single_line", False):
                    text_w = pymupdf.get_text_length(translated, fontname=fontname, fontsize=fs)
                    if text_w <= max_w:
                        use_fs, use_w = fs, text_w
                    else:
                        use_fs = fs * (max_w / text_w) * 0.96
                        use_w = pymupdf.get_text_length(translated, fontname=fontname, fontsize=use_fs) if use_fs >= max(fs * 0.65, 6.0) else None

                    if use_w is not None:
                        if align == pymupdf.TEXT_ALIGN_CENTER:
                            insert_x = max(bbox[0], (bbox[0] + bbox[2] - use_w) / 2.0)
                        elif align == pymupdf.TEXT_ALIGN_RIGHT:
                            insert_x = max(bbox[0], bbox[2] - use_w)
                        else:
                            insert_x = bbox[0]
                        page.insert_text((insert_x, bbox[3] - 1.5), translated, fontsize=use_fs, fontname=fontname, color=color)
                    else:
                        _fit_textbox_with_headroom(page, rect, translated, fontname, fs, color, align, max_expand=40.0)
                else:
                    _fit_textbox_with_headroom(page, rect, translated, fontname, fs, color, align, max_expand=60.0)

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
                shape.finish(color=bg_col, fill=bg_col, fill_opacity=0.94)
                shape.commit()

                fs = max(min((rect.y1 - rect.y0) * 0.75, 14.0), 6.0)
                shape_text = page.new_shape()
                if shape_text.insert_textbox(rect, trans_text, fontsize=fs, fontname=fontname, color=text_col) < 0:
                    shape_text = page.new_shape()
                    shape_text.insert_textbox(rect, trans_text, fontsize=max(fs * 0.8, 5.0), fontname=fontname, color=text_col)
                shape_text.commit()
                total_ocr_translated += 1

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        doc.save(output_path, garbage=4, deflate=True)

        pairs = []
        for b in native_blocks:
            t = native_translations.get(b["global_id"])
            if t:
                pairs.append({"page": b["page_idx"] + 1, "source": b["text"], "target": t})
        for r in ocr_regions:
            t = ocr_translations.get(r["global_id"])
            if t:
                pairs.append({"page": r["page_idx"] + 1, "source": r["text"], "target": t})
        pairs.sort(key=lambda x: x["page"])

        return {
            "total_pages": total_pages,
            "translated_blocks": total_blocks_translated,
            "ocr_blocks_translated": total_ocr_translated,
            "total_translated": total_blocks_translated + total_ocr_translated,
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
      <w:r><w:rPr><w:color w:val="64748B"/><w:sz w:val="20"/></w:rPr><w:t>FolioTrans PDF - Bilingual Comparison Export</w:t></w:r></w:p>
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
