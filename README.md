# MedTrans PDF Skill (`medtrans-pdf`)

專為**醫學與醫療相關科系學生**設計的保留排版 PDF 翻譯 **AI Agent Skill**（同時也支援一般學術與日常 PDF）。  
由正在與你對話的 AI Agent 直接負責翻譯，本地腳本只負責 **PDF 版面解析、RapidOCR 圖表辨識與精準排版寫回**——不再需要額外申請 API Key、架設 Web 伺服器或處理 429/404 錯誤。

## 開發動機

這個 Skill 的起心動念很單純：一開始是為了幫助我的女朋友在學習**職能治療（Occupational Therapy）**時，不用每次面對全英文的原文簡報、教科書與臨床文獻都讀得那麼吃力。

雖然一般的 PDF 文件也都能直接翻譯，但本工具特別針對醫學與復健領域常見的排版與術語做了優化，希望幫助醫學相關科系的學生更輕鬆地閱讀全英文教材，把精力專注在學習專業知識本身。

## 核心特色

- **Phase 1 原生文字層排版**：兩階段 Layout Pass 防重疊、保留原始基線與行內註記（如講義筆記）、自動偵測左／中／右對齊、動態字級縮放與多行防截斷。
- **Phase 2 圖表掃描層 OCR**（選配）：透過本地 `RapidOCR` 辨識圖片／投影片／掃描頁文字，採樣周圍底色與高對比文字色後覆貼譯文。
- **大檔分批機制**：依頁數自動切分 `chunks/chunk_NNN.json`，處理幾十頁以上的論文或講義也不會塞爆 Agent 上下文。
- **雙語對照匯出**：支援輸出雙頁並排比對 PDF 與三欄式 Word（`.docx`）對照表，方便對照原文專有名詞。
- **領域術語規則庫**：內建一般排版、學術論文與臨床醫學／職能治療翻譯規範（`references/`）。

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
