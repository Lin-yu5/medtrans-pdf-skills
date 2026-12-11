# PDF Translation Rules

1. **JSON & IDs**: Output ONLY compact JSON `{"native":{"<id>":"..."},"ocr":{"<id>":"..."}}`. Preserve every `id` 1:1 (no merge/split/drop). Never add translator notes or commentary.
2. **Terms & Identifiers**:
   - Unchanged: brands (`Google`, `PyMuPDF`, `Python`, `GitHub`), acronyms (`CP, GMFCS, MACS, ROM, CIMT, CT, MRI, DNA, RNA, CPU, GPU, API, JSON, HTTP, URL, IEEE, ISO, WHO`), variables, file paths, extensions (`.pdf`, `.py`), code identifiers.
   - Definitions: localized term + acronym (`"Cerebral Palsy (CP)"` -> `"腦性麻痺 (CP)"`).
3. **Citations, Math & Breaks**:
   - Keep `[1]`, `[1-3]`, `(Smith et al., 2024)`, `doi:10.xxxx/...`, `PMID: 12345678`.
   - Keep numbers, `85.4%`, `p < 0.05`, `t = 2.45`, `95% CI [1.2, 3.4]`, `R²`, `α/β/γ`, operators, units (`mg/kg, mm, pt, kHz, Hz`).
   - Preserve intentional title/list breaks; de-hyphenate line-split words (`"con- sidering"` -> `"considering"`).
4. **Typography & Fit**:
   - `zh-TW`: full-width `，、。？！；：「」『』`; half-width space between Latin/digits and CJK (`"針對 CP 患者進行 CIMT 治療"`).
   - Keep translations concise and proportionate to fit original PDF bounding boxes without overflow.
