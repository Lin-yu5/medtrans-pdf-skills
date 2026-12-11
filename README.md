# MedTrans PDF Skill (`medtrans-pdf`)

[English](README.md) | [繁體中文](README_zh.md)

A layout-preserving PDF translation **AI Agent Skill** designed primarily for **medical and healthcare students** (while also supporting general academic and everyday PDFs).  
Your active AI Agent performs the translation directly, while the local Python scripts handle **PDF layout analysis, optional RapidOCR chart/scan recognition, and precision typesetting**—no external LLM API keys, web servers, or 429/404 rate-limit headaches required.

---

## Motivation

This skill started with a simple goal: helping my girlfriend study **Occupational Therapy (OT)** without having to constantly wrestle with dense, all-English lecture slides, textbooks, and clinical papers.

Although it works on general PDF documents as well, `medtrans-pdf` is tuned for medical, rehabilitation, and academic materials so students in healthcare fields can read English sources comfortably and focus their energy on learning clinical concepts rather than fighting language barriers.

---

## Key Features

- **Phase 1 Native Text Layout Engine**: Two-pass layout planning to prevent overlaps, exact baseline preservation (`origin_y`), inline annotation protection (e.g., lecturer notes), automatic left/center/right alignment detection, proportional system CJK font support, and multi-line text fitting.
- **Phase 2 Chart & Scan OCR** (Optional): Uses local `RapidOCR` to detect text inside embedded images, slides, or scanned pages, samples perimeter background/contrast colors, and overlays clean translated labels.
- **Chunked & Token-Optimized Processing**: Splits long documents into compact `chunks/chunk_NNN.json` maps (`--chunk-pages`), deduplicates repeated strings across pages, and pre-filters URLs/DOIs, already-target-language blocks (`--lang`), and `References` citation lists (unless `--include-references` is passed).
- **Bilingual Comparison Exports**: Optionally exports a side-by-side 2-up bilingual PDF and a 3-column Word (`.docx`) comparison table for reviewing original medical terminology alongside translations.
- **Domain Terminology References**: Ships with layout, academic, and clinical/OT medical translation rules (`references/`).

---

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

If you also want to translate text inside scanned pages, slide screenshots, or embedded charts (Phase 2 OCR), install:

```bash
pip install rapidocr-onnxruntime
```

> When `rapidocr-onnxruntime` is not installed, the scripts automatically skip Phase 2 OCR and complete Phase 1 native text translation normally.

### 2. Add to Your Agent Skills Directory

Copy (or `git clone`) the `medtrans-pdf` folder into your Skills directory:

- **Antigravity Global**: `~/.gemini/config/skills/medtrans-pdf/`
- **Project-Scoped**: `<your-project>/.agents/skills/medtrans-pdf/`

Then simply ask your AI Agent in chat: *"Translate this PDF using `medtrans-pdf`."*

---

## Self-Test

```bash
python tests/test_skill.py
```
