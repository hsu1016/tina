# Tina — 韓文語義網絡分析工具

Korean Semantic Network Analysis Tool

從韓文新聞/文本 CSV 資料中提取名詞，進行 TF-IDF 篩選、共現分析、中心性計算及 CONCOR 分群，產出完整的語義網絡分析報告與圖表。支援依分類欄位自動分組，為每個類型獨立執行完整分析。

## Features

| 階段 | 分析方法 | 產出 |
|------|----------|------|
| Step 1 | **TF-IDF** 名詞關鍵字提取 | `tfidf_results.csv` |
| Step 2 | **共現矩陣** + 語意網絡圖 | `cooccurrence_matrix.csv`, `semantic_network.png` |
| Step 3 | **加權中心性指標**（加權連結/中介/接近） | `centrality_report.csv`, `centrality_chart.png` |
| Step 4 | **CONCOR** 結構等價分群 | `concor_clusters.csv`, `dendrogram.png`, `concor_network.png`, `cluster_*_network.png` |

💡 **核心演算法優化特點：**
- **內建道歉文專屬停用詞 (Stopwords)：** 自動過濾 KoNLPy 常誤判的韓文副詞、文法助詞（如 `대해`, `위해`）以及缺乏分析價值的空泛詞（如 `사실`, `부분`），確保網絡圖呈現最有實質意義的主題。
- **結合共現權重的加權中心性：** 採用加權連結中心性 (Weighted Degree Centrality)，並將共現次數轉換為距離權值，修正傳統演算法在密集網絡中容易發生名次並列或中介變為 0 的問題，精準找出議題橋樑。

每次執行會自動建立時間戳資料夾，保留歷次分析結果：

```
output/
└── 20260403_005132/
    ├── 全體/              ← 所有文件的整體分析
    ├── 위반/              ← 「違反」類型
    ├── 실수/              ← 「失誤」類型
    └── 팬덤 관계/          ← 「粉絲關係」類型
```

## Prerequisites

- **Python** 3.10+
- **Java JDK** — KoNLPy 依賴 JPype，需要安裝 JDK 並設定 `JAVA_HOME` 環境變數
- **uv** — Python 套件管理工具（[安裝說明](https://docs.astral.sh/uv/getting-started/installation/)，Mac 可使用 `brew install uv` 安裝）

## Setup

### 1. Clone repo

```bash
git clone <repo-url>
cd tina
```

### 2. 建立虛擬環境並安裝所有依賴

```bash
# 使用 uv 自動建立 .venv 並安裝所有 lock 住的依賴
uv sync
```

> 這會根據 `pyproject.toml` 與 `uv.lock` 精確還原所有套件版本。

### 3. 確認 Java 環境

KoNLPy 的形態素分析器需要 Java，請確認：

```bash
java -version
```

若尚未安裝，請下載 [JDK](https://adoptium.net/) 並設定 `JAVA_HOME`。

> 🍎 **Mac 安裝注意事項：**
> 1. **設定 JAVA_HOME**：建議在你的 bash/zsh 設定檔（如 `~/.zshrc`）中加入配置：`export JAVA_HOME=$(/usr/libexec/java_home)` 來自動尋找 Java 路徑。
> 2. **晶片架構一致性 (Apple Silicon M1/M2/M3)**：請務必確保你的 **Python** 與 **Java JDK** 的架構一致（必須同為 ARM64 或同為 x86_64）。如果架構混用，KoNLPy 底層的 `JPype` 會因為無法讀取 JVM 而拋出錯誤（通常為 Library not loaded 或是 Mach-O 相關錯誤）。

## Usage

### 基本執行（全體 + 各危機類型）

```bash
uv run python main.py
```

### 只跑全體分析（不分組）

```bash
uv run python main.py --no-group
```

### 自訂參數

```bash
# 指定 CSV 與欄位
uv run python main.py --csv data/my_data.csv --column 본문

# 指定分組欄位
uv run python main.py --group-column 카테고리

# 更換分詞器（可選: okt, komoran, hannanum, kkma）
uv run python main.py --tagger komoran

# 調整關鍵字數量
uv run python main.py --top-n 100

# 調整 CONCOR 分群數（2^N 組）
uv run python main.py --concor-splits 3  # → 8 組

# 調整共現最小閾值
uv run python main.py --min-cooccurrence 3

# 跳過圖表生成（只產出 CSV）
uv run python main.py --skip-plots
```

### 完整參數說明

```bash
uv run python main.py --help
```

## Configuration (設定檔修改)

除了透過命令列參數，您也可以直接修改 `config.py` 來存取更多細節設定，或調整預設的系統行為：

- **停用詞表 (`STOPWORDS`)**：
  若想過濾特定字詞，可在 `config.py` 中的 `_GENERAL_STOPWORDS`（一般無意義詞）或 `_DOMAIN_STOPWORDS`（領域相關但無分析價值的詞）集合中加入該詞彙。
- **預設 CSV 欄位名稱**：
  可修改 `CONTENT_COLUMN` 與 `GROUP_COLUMN`，讓程式自動適應您的資料表，不必每次執行都在指令列中指定。
- **過濾過短名詞**：
  可更改 `MIN_NOUN_LENGTH` (預設為 2)，自動過濾掉單一字元的單字。
- **字體與視覺化**：
  若在 Mac 系統上圖表顯示亂碼，可將 `FONT_FAMILY` 改為 `'AppleGothic'`（或其他支援的字體），並可調整 `FIGURE_DPI` 改變圖片匯出的解析度。

## Project Structure

```
tina/
├── config.py               # 全域設定（停用詞、參數、路徑）
├── main.py                 # CLI 進入點，四階段流程 + 分組執行
├── pyproject.toml           # 專案依賴定義
├── uv.lock                 # 依賴版本鎖定
├── data/                   # 放置 CSV 資料檔案
├── output/                 # 分析結果（以時間戳資料夾保存）
└── src/
    ├── loader.py            # CSV 資料載入 + 分組載入
    ├── preprocessor.py      # 文本清理（去 URL/符號/英數字）
    ├── noun_extractor.py    # KoNLPy 名詞提取
    ├── tfidf_analyzer.py    # TF-IDF 分析
    ├── cooccurrence.py      # 共現矩陣建構
    ├── centrality.py        # 中心性指標計算
    ├── concor.py            # CONCOR 分群演算法
    ├── visualizer.py        # 圖表繪製
    └── reporter.py          # 格式化輸出 + CSV 匯出
```

## Dependencies

| 套件 | 用途 |
|------|------|
| `konlpy` | 韓文形態素分析（名詞提取） |
| `scikit-learn` | TF-IDF 向量化 |
| `numpy` | 數值計算 |
| `scipy` | CONCOR 迭代相關 + 階層分群 |
| `networkx` | 網絡建構 + 中心性計算 |
| `matplotlib` | 圖表繪製 |
| `pandas` | 資料表操作 + CSV 匯出 |

## License

MIT
