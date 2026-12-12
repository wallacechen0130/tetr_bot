# 15. 自我對戰聯盟（Self-Play League）

## 15.1 問題

Versus 模式的對手如果永遠固定，PPO 只會學會打那一個對手：
換一個打法就崩（策略崩塌），而且學到的招式可能只是針對
固定對手的漏洞（例如只會等對手送垃圾）。聯盟的做法是讓模型
持續跟「過去的自己」打，贏了才晉升。

## 15.2 迴圈

```
新模型（挑戰者）
    ↓ 與聯盟冠軍打 N 局（預設 20 局）
勝率 >= 55% → 晉升為新冠軍，舊冠軍進池子
勝率 <  55% → 冠軍不變（訓練權重不丟棄，下一輪續訓）
    ↓ 訓練時對手從池子隨機挑（不是永遠打冠軍）
重複
```

* 池子最多 5 個舊冠軍（`POOL_MAX = 5`），超過時淘汰 ELO 最低的。
* ELO：初始 1500，K=32，每局結束更新；晉升看勝率（不是 ELO），
  ELO 只用來決定池子裡誰被淘汰。
* 人類對局在兩個 `HumanSimulator` 裡逐幀跑：雙方共用同一個
  seed（同樣的方塊順序，公平），攻擊進對手 pending 待取消、
  沒消行時 tank 落下，先 top out 的一方輸；逾時比消行/攻擊。
* 全部是離線模擬器對戰，**不連線、不打真人**。

## 15.3 訓練接線（train_ppo --selfplay）

`configs/ppo_human.yaml` 預設 `selfplay.enabled: true`，直接跑就是
聯盟訓練，不用另外接：

```powershell
# Windows / RTX 5050 筆電（先裝 CUDA 版 torch，見 README）
.\.venv\Scripts\python.exe -m scripts.train_ppo --config configs/ppo_human.yaml --timesteps 1000000
```

迴圈（`scripts/train_ppo.py:run_selfplay`）：

1. 池子空時以啟發式教師 bootstrap 為初始冠軍/陪練
   （`League.bootstrap_heuristic`）；IL 權重存在時同時做
   encoder 熱啟動（`train.il_warm_start`，不存在會警告並跳過）。
2. 訓一個 chunk（預設 100k 步）：環境是 `TetrisHumanVersus-v0`，
   每局對手從池子隨機抽一個（`opponent_pool`），雙方同 seed、
   逐幀操作、Zenith 攻擊經濟互送垃圾（B2B charging / Surge /
   combo 倍率 / opener / windup），贏 +10、死 -10（原版獎勵）。
3. chunk 結束存不可變快照 `checkpoints/selfplay/challenger-iterN.zip`，
   對現任冠軍打 20 局挑戰賽（`HumanVersusMatch`）。
4. 勝率 >= 55% 晉升為新冠軍、舊冠軍留在池子（最多 5 個）；
   未晉升冠軍不變，但**訓練權重不丟棄**，下一 chunk 從挑戰者續訓。
5. 每 chunk 的勝率 / ELO / 平均消行 / APM 寫進
   `checkpoints/selfplay/selfplay_log.jsonl`，池子狀態在
   `checkpoints/selfplay/pool.json`。

常用覆寫（不用改設定檔）：

```powershell
# 續訓（池子自動沿用 pool.json；timesteps 是「再訓多少步」）
.\.venv\Scripts\python.exe -m scripts.train_ppo --config configs/ppo_human.yaml --resume checkpoints/ppo-human/final.zip --timesteps 1000000
# OOM / 想加速：調 batch 與 env 數
.\.venv\Scripts\python.exe -m scripts.train_ppo --config configs/ppo_human.yaml --batch-size 128 --n-envs 2
# 只想單人訓、不要聯盟
.\.venv\Scripts\python.exe -m scripts.train_ppo --config configs/ppo_human.yaml --no-selfplay --timesteps 200000
# 手動挑戰賽（不訓練）：挑戰者對冠軍 / 對池子隨機成員
.\.venv\Scripts\python.exe -m scripts.selfplay --challenger checkpoints/ppo-human/final.zip --games 20
.\.venv\Scripts\python.exe -m scripts.selfplay --challenger checkpoints/ppo-human/final.zip --opponent pool --games 20
```

硬體備註（RTX 5050，8GB VRAM）：`device: auto` 自動用 CUDA，
對手推論固定 CPU 省 VRAM；`vec: subproc` 讓 4 個 env 的對手
規劃/推論平行跑（失敗自動退 dummy）。啟發式對手每顆方塊要規劃
一次（CPU 約 40ms/顆，實測），bootstrap 階段環境步進偏慢，
晉升出第一個 PPO 冠軍後對手換成模型推論會快很多。模型對手/挑戰賽推論限制 torch 2 threads（batch=1 多執行緒實測慢一個量級：287ms/幀 → 約 11–17ms/幀，共享 CPU），挑戰賽推論用 device=auto（5050 上走 GPU）。1M 步在
5050 上約 1–2 小時是**估計、未實測**（環境模擬仍是 CPU）。

## 15.4 對手與環境實作

* `envs/gym/human_env.py`：`TetrisHumanEnv` 傳入
  `opponent_spec` / `opponent_pool` 即啟動 versus（不傳維持舊
  `opponent_apm` 行為，向後相容）。對手控制器
  `make_human_controller`：`heuristic`（教師落點轉按鍵閉迴路，
  kick/tuck 落點為近似）、`random` / `hard_drop` / `noop`、
  IL `.pt` 與 PPO `.zip`（皆須 9 維動作頭，80 維落點模型會被擋）。
* `scripts/selfplay.py`：`HumanVersusMatch`（逐幀挑戰賽，每幀
  交替先後手）、`VersusMatch`（舊版落點制）、`League`（池子、
  ELO、bootstrap、晉升）、`run_league`（依模型動作維度自動選
  人類/落點制，`--human` / `--placement` 可強制）。
* 測試：`tests/test_selfplay.py`（ELO、落點對局、池子上限、
  bootstrap、人類對戰、池子抽樣、垃圾 pending 觀測、晉升）。

## 15.5 已知限制

* 啟發式按鍵控制是閉迴路近似：轉向→左右 tap→hard drop，
  T-Spin kick / tuck 落點落不準，教師陪練強度低於落點制教師。
* Versus 攻擊經濟用 Zenith 公開規則（Surge 等），不是 Tetra
  League 規則；League 錄影 IL 是另一條線（docs/14）。
* 逾時局（2 分鐘）以消行/攻擊判定勝負，訓練 reward 不給
  逾時勝負獎勵，避免拖時間刷分。
