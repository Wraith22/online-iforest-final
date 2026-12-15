# Online Isolation Forest 期末專題（Data Mining Group 15）

本專題重現並深入剖析 Leveni 等人的 **Online Isolation Forest（ICML 2024）**，完成 12 份資料集（11 份靜態與 INSECTS 概念漂移串流）之 30 配對種子基準測試、C++17 原生一致加速引擎，以及六大改良方向之實作與消融驗證。

- **組別與成員（Group 15）**：M11515044 張可欣、M11515075 陳冠宇、M11515076 范嘉和、M11515099 王聖鋒
- **繳交文件**：[實作心得報告（PDF，5 頁）](DM_Group_15_實作心得報告.pdf) · [報告投影片（PPTX）](Online%20Isolation%20Forest.pptx) · [繳交壓縮檔（DM_Group_15.zip）](DM_Group_15.zip)
- **詳細實驗報告與證據**：[共用視窗實驗](docs/window_benchmark.md) · [論文深度對照](docs/depth_benchmark.md) · [自動 η 實驗](docs/eta_benchmark.md) · [模擬異常校準](docs/eta_calibration.md) · [個別資料集報告](docs/experiment_report.md) · [補充實驗紀錄](docs/improvements.md) · [實驗數據與稽核](docs/experiment_evidence/README.md)
- **原論文與官方程式碼**：[Leveni et al., ICML 2024](https://proceedings.mlr.press/v235/leveni24a.html) · [原作者 GitHub](https://github.com/ineveLoppiliF/Online-Isolation-Forest)

---

## 核心實驗摘要

| 實驗方向 | 核心改動 | 評估規模 | 關鍵結果（ROC AUC 中位數） |
|---|---|---|---|
| **論文深度公式** | `log₄(n/η)` → `log₂(n/η)`（滿視窗 3 → 6 層） | 12 集 × 30 種子 | **8/12 提升**，等權平均 **+0.0143**；Annthyroid **0.6721 → 0.7458**（26/30 勝，p = 3.24×10⁻⁶） |
| **放大共用視窗** | 訓練視窗 `2048 → 4096`（原公式深度 3 → 3.5） | 12 集 × 30 種子 | **10/12 提升**，等權平均 **+0.0132**，中位數差 **+0.0091**（跨資料集最穩健） |
| **個別資料集鎖定驗證** | INSECTS 事前鎖定 `window = 16384` | 獨立驗證 6 種子／總計 14 種子 | 獨立驗證 **6/6 全勝**（p = 0.03125）；14 種子 **0.7616 → 0.7951 → 0.8185**（時間 1.38×、RSS +0.23 MiB） |
| **斜切與拒絕取樣** | 軸平行 → 尺度正規化斜切＋祖先半空間拒絕取樣 | 4 集 × 30 種子 | 4 份資料皆退步（3 份顯著 p < 0.05），修正取樣後仍未超越原版 |
| **漂移重建與多視窗** | 5 個已知漂移點 Oracle 重建／固定 32 樹多視窗 | Oracle 5 種子／多視窗 30, 5 種子 | Oracle 滑動視窗 **0.818 → 0.809**；多視窗低於較佳單一視窗設定 |
| **自動切分門檻 η** | 3 版無標籤集中度估計＋2 類模擬異常校準 | 12 集 × 5 種子／校準 7 集 × 5 種子 | 最優啟發式 5/12 提升（-0.0009）；模擬校準 1 升 4 降 2 平（-0.0017） |

---

## 實驗環境

本專案於下列環境開發、驗證並量測執行時間與記憶體成本（亦相容 Windows 與 macOS）：

- **作業系統**：Linux x86_64（Ubuntu 24.04；單機成本量測於 Linux 6.18 x86_64 環境執行）
- **Python 版本**：Python 3.12（實測 3.12.14）
- **主要套件版本**（完整鎖定清單見 [`requirements.txt`](requirements.txt)）：
  - `numpy==2.2.6`
  - `pandas==2.3.3`
  - `scikit-learn==1.7.2`
  - `scipy==1.15.3`
  - `matplotlib==3.10.9`
  - `joblib==1.6.0`、`tqdm==4.70.1`
- **選用加速工具**：`g++`（支援 C++17）— 僅在使用 `--native` 編譯執行 `experiments/binary_forest_benchmark.cc` 時需要；未安裝時可直接使用純 Python 執行，兩者數值逐點一致。
- **可重現性控制**：執行大型批次基準時建議設定 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，避免多執行緒搶佔影響平行效率與計時穩定度。

---

## 資料集來源與目錄結構

所有實驗資料皆來自原作者公開之 [Online-Isolation-Forest/datasets](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/main/datasets)（原檔以 Git LFS 託管，為避免重複上傳大型資料檔，本專案 `.gitignore` 排除 `data/`）。

### 1. 下載與放置方式

```bash
# 確認已安裝 git-lfs（若尚未安裝，Ubuntu 可執行 sudo apt-get install git-lfs）
git lfs install

# 下載原作者專案（含 12 份資料集）
git clone https://github.com/ineveLoppiliF/Online-Isolation-Forest.git /tmp/oifor-upstream

# 複製 datasets 目錄至本專案的 data/
cp -r /tmp/oifor-upstream/datasets ./data
```

Windows PowerShell 可執行：

```powershell
git lfs install
git clone https://github.com/ineveLoppiliF/Online-Isolation-Forest.git $env:TEMP\oifor-upstream
Copy-Item -Recurse $env:TEMP\oifor-upstream\datasets .\data
```

### 2. 資料集清單與格式說明

每份 CSV 第一列為欄位名稱，**第一欄為樣本 `id`，中間欄位為數值特徵，最後一欄為標籤（`0` = 正常、`1` = 異常）**。實驗使用的 12 份資料集路徑如下：

| 資料集 | 型態 | 筆數 | 特徵數 | 異常比例 | 本機相對路徑 |
|---|---|---:|---:|---:|---|
| Donors | 靜態 | 619,326 | 10 | 5.93% | `data/stationary/hst/donors.csv` |
| HTTP | 靜態 | 567,498 | 3 | 0.39% | `data/stationary/ifor/Http.csv` |
| Forest Cover | 靜態 | 286,048 | 10 | 0.96% | `data/stationary/ifor/ForestCover.csv` |
| Fraud | 靜態 | 284,807 | 29 | 0.17% | `data/stationary/hst/fraud.csv` |
| Mulcross | 靜態 | 262,144 | 4 | 10.00% | `data/stationary/ifor/Mulcross.csv` |
| SMTP | 靜態 | 95,156 | 3 | 0.03% | `data/stationary/ifor/Smtp.csv` |
| Shuttle | 靜態 | 49,097 | 9 | 7.15% | `data/stationary/ifor/Shuttle.csv` |
| Mammography | 靜態 | 11,183 | 6 | 2.32% | `data/stationary/ifor/Mammography.csv` |
| NYC Taxi Shingle | 靜態 | 10,273 | 48 | 5.22% | `data/stationary/rrcf/nyc_taxi_shingle.csv` |
| Annthyroid | 靜態 | 7,200 | 6 | 7.42% | `data/stationary/ifor/Annthyroid.csv` |
| Satellite | 靜態 | 6,435 | 36 | 31.64% | `data/stationary/ifor/Satellite.csv` |
| INSECTS | 非平穩串流 | 212,514 | 10（取前 10） | 5.51% | `data/non-stationary/kqt/insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male.csv` |

---

## 如何運行程式碼

### 步驟 1：Clone 專案並建立虛擬環境

**Linux / macOS：**

```bash
git clone https://github.com/Wraith22/online-iforest-final.git
cd online-iforest-final
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows（PowerShell）：**

```powershell
git clone https://github.com/Wraith22/online-iforest-final.git
cd online-iforest-final
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 步驟 2：執行單元測試與 C++17 一致性驗證

```bash
# 1. 多視窗與核心介面單元測試（不需外部資料集）
python -m unittest discover -s tests -v

# 2. 驗證 C++17 原生引擎與 Python 參考實作在全部 12 份資料集逐點完全一致（需 data/ 與 g++）
python experiments/check_native_benchmark.py
```

### 步驟 3：重現各項實驗

#### (A) 跨 12 資料集 × 30 配對種子基準（深度上限與共用視窗 4096）

```bash
# 論文深度公式（log₂ vs. 原版 log₄），加 --native 可用 C++17 加速
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/depth_benchmark.py --runs 30 --native
python experiments/depth_benchmark_report.py --runs 30

# 共用訓練視窗 4096 vs. 原版 2048
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/depth_benchmark.py --runs 30 --candidate-window 4096 --native
python experiments/depth_benchmark_report.py --runs 30 --candidate-window 4096
```

#### (B) 個別資料集設定（Annthyroid 論文深度、INSECTS 視窗 16384）

```bash
# Annthyroid：論文深度公式（30 種子，0.6721 → 0.7458）
python experiments/run_experiment.py \
  --dataset data/stationary/ifor/Annthyroid.csv \
  --depth-limit paper --runs 30 --tag final_paper

# INSECTS：視窗 16384（14 種子，0.7616 → 0.8185）
python experiments/run_experiment.py \
  --dataset data/non-stationary/kqt/insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male.csv \
  --window 16384 --no-shuffle --max-features 10 --runs 14 --tag final_w16384
```

#### (C) 斜切與祖先半空間拒絕取樣、漂移點重建、多視窗集成

```bash
# 斜切與受限拒絕取樣（將 --metric 換成 oblique 或 oblique_constrained）
python experiments/run_experiment.py \
  --dataset data/stationary/ifor/Annthyroid.csv \
  --metric oblique_constrained --runs 30 --tag oblique_constrained

# 多視窗集成（固定 32 棵樹平分給 2048 與 4096）
python experiments/run_experiment.py \
  --dataset data/stationary/ifor/Annthyroid.csv \
  --windows 2048 4096 --runs 30 --tag mw2048-4096

# 計算兩組實驗的雙側配對 Wilcoxon 檢定
python experiments/compare.py results/Annthyroid_oifor_summary.csv results/Annthyroid_final_paper_summary.csv
```

#### (D) 自動切分門檻 η（三代統計量啟發式與模擬異常校準）

```bash
# 三代統計量啟發式（可選 joint / split-only / trimmed）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/depth_benchmark.py --adaptive-eta trimmed
python experiments/depth_benchmark_report.py --adaptive-eta trimmed

# 模擬異常校準法（7 份資料集 × 5 配對種子）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/eta_calibration.py
```

#### (E) 單機執行時間與峰值記憶體（RSS）量測

```bash
python experiments/profile_report.py
```

### 步驟 4：輸出結果說明

- 單資料集腳本（`run_experiment.py`）會輸出至 `results/`：
  - `*_summary.csv`：每次種子的 ROC AUC 與執行時間
  - `*_run<i>.npz`：逐點異常分數與真實標籤（供 `windowed_auc.py` 與 `report_analysis.py` 繪圖）
- 跨資料集基準腳本（`depth_benchmark.py`）支援斷點續跑，並自動寫入每組種子的 SHA-256 資料雜湊檢查點。
- 本專題所有已完成之逐種子 CSV、事前鎖定紀錄 JSON 與單機成本量測均已歸檔於 [`docs/experiment_evidence/`](docs/experiment_evidence/README.md)，無需重跑即可直接查閱。

---

## 專案目錄結構

```text
online-iforest-final/
├── OnlineIForest/                        # 模型核心與擴充模組
│   ├── onlineiforest.py                  # 抽象基底與工廠介面
│   ├── onlineitree.py                    # 樹基底與路徑長度公式
│   ├── multiwindow_onlineiforest.py      # 多視窗集成模型
│   ├── adaptive_eta_onlineiforest.py     # 無標籤自動選擇 η 模型
│   └── BoundedRandomProjectionOnlineIForest/
│       └── boundedrandomprojection_onlineitree.py  # 論文深度、斜切與受限拒絕取樣
├── experiments/                          # 實驗、統計比較、成本剖析與 C++ 加速引擎
│   ├── run_experiment.py                 # 單資料集評估腳本
│   ├── depth_benchmark.py                # 12 資料集基準測試（支援深度／視窗／自動 η）
│   ├── depth_benchmark_report.py         # 基準結果報表與長條圖生成
│   ├── binary_forest_benchmark.cc        # C++17 原生一致加速引擎
│   ├── check_native_benchmark.py         # Python 與 C++17 逐點一致性驗證
│   ├── eta_calibration.py                # 模擬異常自動校準 η 實驗
│   ├── compare.py                        # 雙側配對 Wilcoxon 統計檢定
│   ├── windowed_auc.py                   # 滑動視窗 AUC 計算
│   └── profile_report.py                 # 單機時間與峰值記憶體量測
├── tests/
│   └── test_multiwindow.py               # 單元測試
├── docs/                                 # 分項實驗報告與 experiment_evidence/ 原始數據
├── figures/                              # 報告使用之實驗圖表
├── Online Isolation Forest.pptx          # 期末報告投影片
├── DM_Group_15_實作心得報告.pdf           # 期末實作心得報告（5 頁正式版）
├── DM_Group_15.zip                       # Moodle 繳交用壓縮檔（內含 DM_Group_15_投影片.pptx 與 DM_Group_15_實作心得報告.pdf）
└── requirements.txt                      # Python 鎖定套件版本
```
