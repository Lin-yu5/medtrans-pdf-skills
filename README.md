# MedTrans PDF Skill (`medtrans-pdf`)

[English](README.md) | [繁體中文](README_zh.md)

A layout-preserving PDF translation **AI Agent Skill** designed primarily for **medical and healthcare students** (while also supporting general academic and everyday PDFs).  
Your active AI Agent performs the translation directly, while the local Python scripts handle **PDF layout analysis, optional RapidOCR chart/scan recognition, and precision typesetting**—no external LLM API keys, web servers, or 429/404 rate-limit headaches required.

---

## Motivation

Medical, rehabilitation, and allied-health students—such as those in **Occupational Therapy (OT)**—regularly rely on dense, English-language lecture slides, textbooks, and clinical literature that combine multi-column layouts, embedded figures, and domain-specific terminology. Existing PDF translation tools often break page formatting, omit text inside charts and scanned slides, or depend on paid external APIs that introduce cost and data-privacy concerns.

`medtrans-pdf` addresses these challenges by decoupling **local document layout analysis and offline OCR** from **AI Agent translation**, preserving original typesetting and bilingual terminology traceability so learners and researchers can focus directly on clinical and academic concepts.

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
