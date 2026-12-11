# MedTrans PDF Skill (`medtrans-pdf`)

[English](README.md) | [繁體中文](README_zh.md)

專為**醫學與醫療相關科系學生**設計的保留排版 PDF 翻譯 **AI Agent Skill**（同時也支援一般學術與日常 PDF）。  
由正在與你對話的 AI Agent 直接負責翻譯，本地 Python 腳本只負責 **PDF 版面解析、RapidOCR 圖表辨識與精準排版寫回**——不再需要額外申請 API Key、架設 Web 伺服器或處理 429/404 錯誤。

---

## 開發動機

這個 Skill 的起心動念很單純：一開始是為了幫助我的女朋友在學習 **職能治療（Occupational Therapy）** 時，不用每次面對全英文的原文簡報、教科書與臨床文獻都讀得那麼吃力。

雖然一般的 PDF 文件也都能直接翻譯，但本工具特別針對醫學與復健領域常見的排版與術語做了優化，希望幫助醫學相關科系的學生更輕鬆地閱讀全英文教材，把精力專注在學習專業知識本身。

---

## 核心特色

- **Phase 1 原生文字層排版**：兩階段 Layout Pass 防重疊、保留原始基線（`origin_y`）與行內註記（如講義筆記）、自動偵測左／中／右對齊、系統等比例中文字型支援與多行防截斷。
- **Phase 2 圖表掃描層 OCR**（選配）：透過本地 `RapidOCR` 辨識圖片／投影片／掃描頁文字，採樣周圍底色與高對比文字色後覆貼譯文。
- **大檔分批與省 Token 機制**：依頁數切分精簡字典格式 `chunks/chunk_NNN.json`（`--chunk-pages`），自動跨頁去重並預先過濾純網址／DOI、已為目標語言之區塊（`--lang`）與 `References` 書目條目（可透過 `--include-references` 保留）。
- **雙語對照匯出**：支援輸出雙頁並排比對 PDF 與三欄式 Word（`.docx`）對照表，方便對照原文專有名詞。
- **領域術語規則庫**：內建一般排版、學術論文與臨床醫學／職能治療翻譯規範（`references/`）。

---

## 安裝方式

### 1. 安裝 Python 依賴

```bash
pip install -r requirements.txt
```

若需要翻譯掃描頁、投影片截圖或圖表內的文字（Phase 2 OCR），請額外安裝：

```bash
pip install rapidocr-onnxruntime
```

> 未安裝 `rapidocr-onnxruntime` 時，腳本會自動跳過 Phase 2 OCR 並正常完成 Phase 1 文字層翻譯。

### 2. 安裝到 Agent Skills 目錄

將整個 `medtrans-pdf` 資料夾複製（或 `git clone`）到你的 Skills 目錄：

- **Antigravity 全域**：`~/.gemini/config/skills/medtrans-pdf/`
- **專案共用**：`<你的專案>/.agents/skills/medtrans-pdf/`

之後只要在對話中請 Agent「用 `medtrans-pdf` 幫我翻譯這份 PDF」即可。

---

## 自我檢查

```bash
python tests/test_skill.py
```
