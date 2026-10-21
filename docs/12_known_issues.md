# 12. 修正記錄與已知問題

本檔記錄實測踩到的 bug（含根因與修正後的驗證數字），以及目前尚未解決的限制。

## 已修正

### Bug 1：IL loss 爆到 1e7（`label_smoothing` × masked logits）

**症狀**：訓練時 `train_loss ≈ 9,398,106`、`val_loss ≈ 9,403,019`，top1 只有 0.15。

**根因**：模型 forward 會把不合法動作的 logits 壓到 `-1e9`（`policies/action_heads.py:masked_logits`）。
但 `torch.nn.functional.cross_entropy(label_smoothing>0)` 的平滑項是對**全部 80 個類別**取平均，
於是那些 `-1e9` 被一起平均進來：

```text
實測：CE(no smoothing) = 3.41          ← 正常
      CE(smoothing=0.02) = 10,500,003  ← 爆炸
      mean(log_softmax over 80) = -5.25e8
      0.02 × 5.25e8 ≈ 1.05e7（與觀測值同量級）
```

（非法動作比例約 47%，與實際盤面的 43.6/80 一致。）

**修正**：新增 `policies/action_heads.py:masked_cross_entropy()`，平滑項只在合法動作上平均；
`trainers/il_trainer.py` 改用它，並修正 top-k KL 項（只保留「分數有限且落在 action mask 內」的候選，
教師分數先做 per-sample min-max 正規化再套溫度 softmax）。

**驗證**：`tests/test_il_loss.py`（6 項，其中一項刻意斷言 plain CE 仍會 >1e6，避免有人改回去）。
修正後 loss 回到 2.8–3.7 的正常範圍。

### Bug 2：survival 模式偷偷變成 40L

**症狀**：`TetrisSurvival-v0` 的 episode 在 **40 行**就 `terminated`（`top_out=False`）；
資料集每局只有約 100 顆方塊。

**根因**：`GameConfig.from_dict()` 用
`{k: v for k, v in overrides.items() if v is not None}` 過濾覆寫值，
導致 survival 模式用來「取消行數目標」的 `target_lines=None` 被丟掉，
於是沿用 `configs/default.yaml` 的 `env.target_lines: 40`。

**修正**：改成直接 `env.update(overrides)`，並在註解說明「None 是有效覆寫值（代表取消限制）」。

**驗證**：`tests/test_env_api.py` 新增 2 項測試（各模式限制不互相汙染、survival 不會在 40 行結束）。
修正後 survival 局跑滿 120 秒（240 顆、95 行），單局樣本數從 ~100 提升到 240（2.4 倍）。

### Bug 3：`--no-warm-start` 沒有作用

**症狀**：`python -m scripts.train_ppo --no-warm-start` 仍然載入 IL 權重（log 顯示 `IL warm start：95/95`）。

**根因**：CLI 只把 `il_weights` 設成 `None`，但 `PPOTrainer.run()` 在 `il_weights is None` 時
會回頭讀 `configs/ppo.yaml` 的 `train.il_warm_start`，等於沒有關閉。

**修正**：`scripts/train_ppo.py` 在 `--no-warm-start` 時一併把 config 的 `il_warm_start` 設為 `None`。

### Bug 4：`sync_drive` 的 `FileNotFoundError: [WinError 2]`

**症狀**：`python -m scripts.sync_drive --drive "G:\MyDrive\tetrio-ai"` 失敗，
訊息是 `FileNotFoundError: [WinError 2] 系統找不到指定的檔案。: 'G:\MyDrive'`。

**根因**：不是反斜線寫錯（`pathlib` 會自動把 `\\` 正規化）。真正原因是
**Google Drive 桌面版的資料夾名稱跟著系統語系**：這台機器上是
`G:\我的雲端硬碟`（中文），不是 `G:\MyDrive`。而 Google Drive 的虛擬磁碟
不允許建立最上層資料夾，所以 `mkdir(parents=True)` 只回了看不懂的 WinError 2。

**修正**：

1. `envs/config.py` 新增 `normalize_user_path()`（處理重複分隔符、`/`、引號、`~`、環境變數，
   並保留 UNC 開頭的 `\\`）與 `find_google_drive_roots()`（掃描所有磁碟找出「我的雲端硬碟」）。
2. `scripts/sync_drive.py` 改用它們，新增 `--list-drives`，路徑不存在時直接列出偵測到的
   Drive 資料夾與建議指令，並把 `OSError` 轉成可行動的說明。
3. 同步時排除 `__pycache__`、`*.pyc`、`.venv` 等本機產物。

**正確用法**：

```powershell
python -m scripts.sync_drive --list-drives
#   G:\我的雲端硬碟
#     建議的專案路徑：--drive "G:\我的雲端硬碟\tetrio-ai"
python -m scripts.sync_drive --drive "G:\我的雲端硬碟\tetrio-ai"
```

## 已知限制

### 準確率達標 ≠ 會玩：行為克隆的誤差累積（compounding error）

**症狀**：IL 訓練到 28 epochs、top-1 = **0.4929**（已達階段目標 0.45），
但實際下場 40L 只活 **30.7 顆**、0 行、終局 43 個洞；
從它微調出來的 PPO 更差（**8 顆**就 top out）。

**根因**：行為克隆只在「教師走過的盤面」上學習。模型一步走錯，
就進入教師資料幾乎沒涵蓋的狀態，下一步更容易錯，錯誤會迅速累積。
以 Tetris 為例，平均每步約一半機率選錯落點，幾顆方塊後盤面就會出現洞與高堆疊 ——
**top-1 這個離線指標無法反映這種序列性的崩壞**。

**解法（已實作）**：DAgger（Dataset Aggregation）

```powershell
# 讓目前模型自己玩，教師在「模型走到的盤面」上重新標註
python -m scripts.aggregate_dagger --model checkpoints/il/best.pt \
    --data-root datasets/heuristic-v1 --episodes 40 --beta 0.5

# 重新訓練（新樣本已合併進同一份資料集）
python -m scripts.train_il --data-root datasets/heuristic-v1 --epochs 30
```

* `beta` 是「聽教師的機率」：0.5 表示一半用教師動作（避免一路歪掉）、
  一半用模型動作（才能蒐集到模型會犯錯的狀態）。
* 建議跑 **3–5 輪**，每輪後重訓 IL；只看模型自己死的盤面，學到的修正最直接。
* 第一輪實測：60 局、教師比例 0.51、新增 **3,832 筆**（資料集 2,067,063 筆 / 421 shards）。

**給後續開發的建議**：評估 IL 時除了 top-1，一定要加上
「實際下場存活顆數 / 完成 40L 的比率」，否則很容易出現「指標漂亮但不會玩」。

### Bug 5：`best.zip` 從來沒被存下來

**症狀**：`python -m scripts.evaluate --agent policy --model checkpoints/ppo/best.zip`
→ `FileNotFoundError: checkpoints/ppo/best.zip`；TensorBoard 也看不到 reward 曲線。

**根因**：`PPOTrainer.build_vec_env()` 直接用 `DummyVecEnv`/`SubprocVecEnv`，
外層沒有 `VecMonitor`。SB3 的 episode 統計（`info["episode"]`、`rollout/ep_rew_mean`）
是由 Monitor 產生的，少了它 `BestModelCallback` 永遠等不到 episode 結束，
自然存不出 `best.zip`。

**修正**：`build_vec_env()` 改為 `VecMonitor(base_env, filename=.../monitor.csv)`。

### Bug 6：`PolicyAgent` 從頭到尾都是壞的

**症狀**：載入 IL checkpoint 後跑評估會出現矩陣維度不符，或（更糟）看似正常但其實是隨機權重。

**根因**（兩個獨立的錯）：

1. `_vector()` 用 `FLAT_KEYS`（含棋盤）攤平 → 560 維，但網路要的是 160 維的 `VECTOR_KEYS`。
2. 建構網路時固定用 `resnet`，載入 `small_cnn` 的 checkpoint 時因為 `strict=False`
   **什麼都沒載到卻不報錯**。

**修正**：改用 `vector_from_observation()`；新增 `_infer_network()`
從 checkpoint 設定或 state_dict 的 key 推斷架構，並在匹配率 < 80% 時大聲警告；
若 checkpoint 來自 `--limit` 小樣本訓練也會提醒。

### Bug 7：PPO 不能只靠網路名稱「剛好一樣」

**症狀**：IL 用 `small_cnn`、PPO 用 `resnet` 時，warm start 只載入 17/95 個張量，
PPO 實質從隨機策略開始訓練，結果模型只活 7 顆方塊就 top out。

**修正**：warm start 後計算匹配率，< 80% 就印出「等於幾乎沒有熱啟動」的警告；
一頁式 notebook 也改成 `ppo_config['model']['network'] = il_config.network`
（PPO 自動沿用 IL 的網路），並在短跑 cell 印出 `IL 權重轉移: loaded/total`。

### Bug 8：`sync_drive --direction from_drive` 會蓋掉本機原始碼

**症狀**：同步後本機 `datasets/reader.py` 變舊、`resolve_relative` 消失，測試開始失敗。

**根因**：`sync()` 只比對檔案大小，且把 `datasets/` 底下的 `.py` 原始碼也當成資料同步；
Drive 上是舊版時，`from_drive` 就會用舊程式碼覆蓋本機的新版。

**修正**：同步排除原始碼與文件（`.py` / `.md` / `.yaml` / `.ipynb` …）與
`desktop.ini` 之類的中繼檔；大小不同時再比對修改時間，**不會**用較舊的檔案蓋掉較新的檔案
（除非加 `--overwrite`），並在報告中列出 `kept_newer` 清單。

### PPO 的 `.zip` 不能用 PolicyAgent 載入

SB3 的模型是 zip 壓縮檔，`torch.load` 讀不了。已新增 `PPOAgent`，
且 `scripts/evaluate.py` 會依副檔名自動選擇（`.pt` → IL、`.zip` → PPO）：

```powershell
python -m scripts.evaluate --agent policy --model checkpoints/ppo/best.zip --env-id Tetris40L-v0 --episodes 3
# 或明確指定
python -m scripts.evaluate --agent ppo    --model checkpoints/ppo/best.zip
```

### IL top-1 準確率的先天天花板

教師的最佳落點常常與次佳幾乎同分：

| 指標 | 實測（28,800 樣本） |
|---|---|
| rank1 − rank2 分數差中位數 | 5.48 |
| 差距 < 0.5 的樣本比例 | **20.8%** |
| 差距 < 0.1 的樣本比例 | **13.6%** |

也就是說，約 14–21% 的樣本「標籤本身是雜訊」（兩個落點實質等價，教師只是取排序第一個）。
因此 top-1 精確匹配有結構性上限；本專案另外提供 `top1_tolerant` 指標
（預測落點的教師分數與最佳分數差距 ≤ 0.5 即算正確）來衡量真正的決策品質。

**實測學習曲線**（28,800 樣本、`small_cnn`、batch 512、本機 CPU）：

| epoch | train_loss | val_loss | top1 | top3 | top1_tolerant |
|---|---|---|---|---|---|
| 5 | 3.212 | 3.177 | 0.300 | 0.536 | 0.326 |
| 10 | 2.624 | 2.787 | 0.371 | 0.629 | 0.401 |
| 20 | 1.756 | 2.430 | 0.471 | 0.718 | 0.505 |
| **28（最佳）** | 1.283 | 2.373 | **0.485** | **0.734** | **0.518** |

（修正前同一份程式碼：top1 ≈ 0.15。）

e20–e28 之後 train 明顯低於 val（1.28 vs 2.37）代表**已經開始過擬合**，
要再往上推需要的是**更多資料**而不是更多 epoch：

```powershell
python -m scripts.generate_dataset --episodes 1000 --workers 8 --max-pieces 240   # ~240k 樣本
python -m scripts.train_il --data-root datasets/heuristic-v2 --network resnet --epochs 60
```

建議的階段目標：29k 樣本 → top1 ≥ 0.45；240k 樣本 + `resnet` → top1 ≥ 0.65（尚待實測）。

### 其他既有取捨

| 項目 | 說明 |
|---|---|
| 180° kick 表 | TETR.IO 未完整公開，使用社群近似值（`configs/rules_tetrio.yaml` 標記 `kicks_180_approximate`） |
| tuck 型落點 | 高階動作列舉只涵蓋「出生列 BFS + hard drop」與「落地後再旋轉」，不含先下降再橫移的 tuck |
| `target_apm` | 是**上限**而非目標；實際 APM 需要 PPO 訓練才會追上（見 04 節實測表） |
| TETR.IO 接入 | 僅介面與 stub，未實作螢幕擷取與按鍵注入 |
