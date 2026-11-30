# FolioTrans PDF Skill (`foliotrans-pdf`)

將「文脈 FolioTrans」的雙階段 PDF 排版翻譯引擎抽離為獨立的 **AI Agent Skill**。  
由正在與你對話的 AI Agent 直接負責翻譯，腳本只負責本地的 **PDF 解析、RapidOCR 圖表辨識與精準排版寫回**——不再需要額外申請 API Key、架設 Web 伺服器或處理 429/404 錯誤。

## 核心特色

- **Phase 1 原生文字層排版**：1.5pt 抹除補償消除殘影、自動偵測左／中／右對齊、動態字級縮放與多行 `insert_textbox` 防截斷。
- **Phase 2 圖表掃描層 OCR**（選配）：透過本地 `RapidOCR` 辨識圖片／投影片／掃描頁文字，採樣周圍底色與高對比文字色後覆貼譯文。
- **大檔分批機制**：依頁數自動切分 `chunks/chunk_NNN.json`，處理幾十頁以上的論文也不會塞爆 Agent 上下文。
- **雙語對照匯出**：支援輸出雙頁並排比對 PDF 與三欄式 Word（`.docx`）對照表。
- **領域術語規則庫**：內建一般排版、學術論文與臨床醫學翻譯規範（`references/`）。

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

將整個 `foliotrans-pdf` 資料夾複製（或 `git clone`）到你的 Skills 目錄：

- **Antigravity 全域**：`~/.gemini/config/skills/foliotrans-pdf/`
- **專案共用**：`<你的專案>/.agents/skills/foliotrans-pdf/`

之後只要在對話中請 Agent「用 `foliotrans-pdf` 幫我翻譯這份 PDF」即可。

## 自我檢查

```bash
python tests/test_skill.py
```
