---
name: medtrans-pdf
description: >-
  Medical and academic PDF translator that preserves layout, alignment, fonts,
  colors, and embedded images or scanned charts (via RapidOCR), with optional
  bilingual side-by-side PDF and DOCX comparison exports. Designed primarily to
  help medical, occupational therapy, and healthcare students read English
  lecture slides, textbooks, and clinical literature, while also supporting
  general PDFs without requiring external LLM API keys.
---

# MedTrans PDF (`medtrans-pdf`)

Layout-preserving, two-phase PDF translation powered by PyMuPDF and optional RapidOCR.
You (the AI agent) perform the translation directly—no external API keys, rate limits, or web servers are needed.

## Workflow

### Step 1: Extract text blocks & OCR regions

Run `extract.py` from this skill's `scripts/` directory:

```bash
python "{skill_dir}/scripts/extract.py" "<input.pdf>" --out-dir "<work_dir>" --chunk-pages 15 --lang zh-TW
```

- `--lang`: Target language (`zh-TW` default, `zh-CN`, `en`, `ja`, `ko`, `es`, `fr`, `de`); pre-filters standalone URLs/DOIs and blocks already in the target CJK script.
- `--include-references`: Also emit `References` / `Bibliography` citation entries (by default only the section heading is emitted and citation entries stay in original source text).
- `--no-ocr`: Skip RapidOCR image/scan recognition (faster for pure text PDFs).
- Output in `<work_dir>`:
  - `manifest.json`: Document metadata, page types (`text`, `scan`, `mixed`, `empty`), block geometry, and `dedup_native` / `dedup_ocr` mappings for repeated strings.
  - `chunks/chunk_001.json`, `chunk_002.json`, ...: Compact deduplicated items grouped by page range:

```json
{"chunk_index":1,"page_range":[1,15],"native":{"0":"..."},"ocr":{"0":"..."}}
```

### Step 2: Load rules & translate chunks

Read only the reference files needed for the document:
- Always read [references/translation_rules.md](./references/translation_rules.md).
- For academic papers, textbooks, or reports: also read [references/academic_rules.md](./references/academic_rules.md).
- For medical, clinical, or rehabilitation literature: also read [references/medical_terms.md](./references/medical_terms.md).

For each `chunks/chunk_NNN.json`, translate every `"<id>": "<text>"` entry in `native` and `ocr` into the target language while preserving exact string IDs, and write compact JSON (no indentation bloat) to `<work_dir>/translated/chunk_NNN.json`:

```json
{"native":{"0":"譯文內容..."},"ocr":{"0":"圖表標籤譯文..."}}
```

- Repeated blocks deduplicated in `manifest.json` propagate automatically during rendering.

- Keep translations concise and proportionate to the original text length so they fit neatly inside the original bounding boxes.
- For large PDFs with many chunks, translate sequentially by chunk or fan out chunks to subagents.

### Step 3: Render translated PDF (& optional bilingual exports)

```bash
python "{skill_dir}/scripts/render.py" "<input.pdf>" "<work_dir>/manifest.json" "<work_dir>/translated" "<output.pdf>" --lang zh-TW --font-style mingti
```

Optional flags:
- `--lang`: `zh-TW` (default), `zh-CN`, `en`, `ja`, `ko`, `es`, `fr`, `de`
- `--font-style`: `mingti` (serif, default for CJK), `heiti` (sans-serif), `kaiu`
- `--bilingual "<bilingual_output.pdf>"`: Export a side-by-side 2-up original/translated comparison PDF.
- `--docx "<comparison.docx>"`: Export a 3-column (page, source, target) Word comparison table.

### Step 4: Verify output

Confirm `render.py` exits with code `0` and check the printed summary:
- `total_pages` matches the input PDF.
- `translated_blocks` and `ocr_blocks_translated` are non-zero for non-empty documents.
- `overflows` and `overlaps` are `0` (or near zero; inspect any listed `[overflow]` / `[overlap]` items if non-zero).
- Open or spot-check `<output.pdf>` if the user asks for visual verification.
