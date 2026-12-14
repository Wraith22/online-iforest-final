# Online Isolation Forest 期末專題（Data Mining Group 15）

本專題重現並深入剖析 Leveni 等人的 **Online Isolation Forest（ICML 2024）**，完成 12 份資料集（11 份靜態與 INSECTS 概念漂移串流）之 30 配對種子基準測試、C++17 原生一致加速引擎，以及六大改良方向之實作與消融驗證。

- **組別與成員（Group 15）**：M11515044 張可欣、M11515075 陳冠宇、M11515076 范嘉和、M11515099 王聖鋒
- **繳交文件**：[實作心得報告（PDF）](DM_Group_15_實作心得報告.pdf) · [報告投影片（PPTX）](Online%20Isolation%20Forest.pptx) · [繳交壓縮檔（DM_Group_15.zip）](DM_Group_15.zip)
- **詳細實驗報告與證據**：[共用視窗實驗](docs/window_benchmark.md) · [論文深度對照](docs/depth_benchmark.md) · [自動 η 實驗](docs/eta_benchmark.md) · [模擬異常校準](docs/eta_calibration.md) · [個別資料集報告](docs/experiment_report.md) · [實驗數據與稽核](docs/experiment_evidence/README.md) · [論文原始碼](https://github.com/ineveLoppiliF/Online-Isolation-Forest)

## 核心實驗摘要

| 實驗方向 | 核心改動 | 評估規模 | 關鍵結果（ROC AUC 中位數） |
|---|---|---|---|
| **論文深度公式** | `log₄(n/η)` → `log₂(n/η)`（滿視窗 3 → 6 層） | 12 集 × 30 種子 | **8/12 提升**，等權平均 **+0.0143**；Annthyroid **0.6721 → 0.7458**（26/30 勝，p = 3.24e-6） |
| **放大共用視窗** | 訓練視窗 `2048 → 4096`（原公式深度 3 → 3.5） | 12 集 × 30 種子 | **10/12 提升**，等權平均 **+0.0132**，中位數差 **+0.0091**（跨資料集最穩健） |
| **個別資料集鎖定驗證** | INSECTS 事前鎖定 `window = 16384` | 獨立驗證 6 種子／總計 14 種子 | 獨立驗證 **6/6 全勝**（p = 0.03125）；14 種子 **0.7616 → 0.7951 → 0.8185**（時間 1.38×、RSS +0.23 MiB） |
| **斜切與拒絕取樣** | 軸平行 → 尺度正規化斜切＋祖先半空間拒絕取樣 | 4 集 × 30 種子 | 4 份資料皆退步（3 份顯著 p < 0.05），修正取樣後仍未超越原版 |
| **漂移重建與多視窗** | 5 個已知漂移點 Oracle 重建／固定 32 樹多視窗 | Oracle 5 種子／多視窗 30, 5 種子 | Oracle 滑動視窗 **0.818 → 0.809**；多視窗低於較佳單一視窗設定 |
| **自動切分門檻 η** | 3 版無標籤集中度估計＋2 類模擬異常校準 | 12 集 × 5 種子／校準 7 集 × 5 種子 | 最優啟發式 5/12 提升（-0.0009）；模擬校準 1 升 4 降 2 平（-0.0017） |

## 個別資料集設定

Annthyroid 用 30 個種子重現論文的深度公式。視窗固定 2048，滿視窗時的深度門檻由原始程式的 3 變為論文的 6，整體 ROC AUC 中位數由 **0.6721 提高至 0.7458**。

INSECTS 用相同的 14 個種子比較視窗。整體 ROC AUC 中位數由 **0.7616**（2048）提高至 **0.7951**（4096），再到 **0.8185**（16384）。

## 執行與重現

用 Python 3.12 建立虛擬環境並安裝依賴。資料請用 Git LFS 下載[原作者的資料集](https://github.com/ineveLoppiliF/Online-Isolation-Forest/tree/main/datasets)，將 `datasets` 複製為本專案的 `data`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python experiments/check_native_benchmark.py
python experiments/depth_benchmark.py --runs 30
python experiments/depth_benchmark.py --runs 30 --candidate-window 4096
python experiments/depth_benchmark.py --adaptive-eta trimmed
python experiments/eta_calibration.py
python experiments/run_experiment.py --dataset data/stationary/ifor/Annthyroid.csv --depth-limit paper --runs 30 --tag final_paper
python experiments/run_experiment.py --dataset data/non-stationary/kqt/insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male.csv --window 16384 --no-shuffle --max-features 10 --runs 14 --tag final_w16384
```

Linux 安裝 `g++` 後，可在兩組 30 種子的指令加上 `--native` 加速。Windows 使用 `.venv\Scripts\activate`。輸出在 `results/`。其他歷史實驗見[補充紀錄](docs/improvements.md)。
