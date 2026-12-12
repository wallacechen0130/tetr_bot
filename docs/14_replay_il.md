# 14. 從 TETR.IO 錄影學人類操作（Replay IL）

## 14.1 目標

不用啟發式教師，改用人類頂尖玩家的真實操作來做模仿學習：
輸入是人類在某一幀看到的棋盤狀態，輸出是人類那一幀按下的按鍵。
配 `TetrisHuman-v0`（9 個低階動作）使用。

## 14.2 錄影來源（全部公開，不登入、不玩線上）

| 資料 | 來源 | 說明 |
|---|---|---|
| 榜單 | `GET https://ch.tetr.io/api/records/zenith_global?limit=100` | Quick Play（Zenith）前 100 名；官方 Tetra Channel API，文件見 https://tetr.io/about/api/；速率限制約 1 req/秒，榜單快取 10 分鐘 |
| 榜單 | `.../zenithex_global`、`.../40l_global`、`.../blitz_global` | Expert Quick Play / 40 LINES / Blitz |
| 錄影檔 | `GET https://inoue.szy.lol/api/replay/{replayid}` | 社群儲存（TetraStats 使用的來源）；404 = 找不到、403 = 拒絕；也可在 https://tetr.io/#r:{replayid} 觀看 |

抓取腳本：`scripts/fetch_replays.py`。

```bash
# Quick Play 前 100 名全部抓下來（約 10 分鐘，1.2 秒/請求）
python -m scripts.fetch_replays.py --mode zenith --limit 100 --out replays/zenith-top100
# 40L 前 100 名
python -m scripts.fetch_replays.py --mode 40l --limit 100 --out replays/40l-top100
# 單一錄影
python -m scripts.fetch_replays.py --replay-id 25bf3326f56d --out replays/single
```

2026-12-12 實測：Quick Play 前 100 名全部抓到（ok=100，failed=0），
每局約 0.8–1.6MB，總計約 83MB。

## 14.3 .ttr 格式（已驗證）

.ttr 是 JSON 純文字：

* 頂層：`id`、`gamemode`、`ts`、`users`、`replay`、`version`。
* `replay`：`frames`（60fps 總幀數）、`events`、`options`、`results`。
* `events`：`frame`、`type`、`data`。type 有 `start` / `end` /
  `keydown` / `keyup` / `ige`（zenith 才有）。keydown/keyup 的 data
  是 `{key, subframe, hoisted?}`，key 名稱是 `moveLeft` /
  `moveRight` / `rotateCW` / `rotateCCW` / `rotate180` /
  `softDrop` / `hardDrop` / `hold`。
* `options`：`seed`、handling（`arr`/`das`/`dcd`/`sdf`）、`bagtype`、
  `no_szo`、`spinbonuses`、40L 的 `objective_count`。
* `results.stats`：`lines`、`piecesplaced`、`inputs`、`holds`、
  `finaltime`、`clears`（singles/doubles/triples/quads）、
  `garbage`、`finesse`。
* Zenith 的 `ige` 事件包含對手送的垃圾攻擊：`{type: "interaction",
  data: {type: "garbage", amt, x, ...}}`，`amt` 是攻擊量（先進
  pending 佇列，可被消行取消、沒消行才 tank 落下），洞欄位由
  messiness RNG 決定，不是 `x` 直接落下。

解析器：`replays/ttr.py:parse_ttr()`。

## 14.4 重播原理

1. 用錄影的 `seed` 產生方塊順序。TETR.IO 的 RNG 是 Park-Miller
   （MINSTD，`a=16807`、`m=2147483647`）+ Fisher-Yates 洗牌，
   洗牌前陣列固定為 `ZLOSIJT`（`envs/engine/rng.py`）。
   這顆 RNG 與 lemoncove/tetrio-bot-docs 的文件、tetrio-tui 的
   獨立實作完全一致（`tests/test_rng.py` 對照文件偽代碼驗證）。
2. 把每幀的 keydown/keyup 餵進 `HumanSimulator`（按住語意 +
   DAS/ARR + 錄影的 handling），逐幀重建人類每一顆方塊落子前
   的棋盤狀態，產生 `(state, 低階動作)` 樣本。
3. 只有最終統計驗證通過的錄影才採納：重播結束時的
   pieces/lines 必須與 `results.stats` 一致。

轉換腳本：`scripts/replay_to_dataset.py`，輸出 datasets/ 格式
（npz shards + manifest.json，SAMPLE_KEYS 與 heuristic 資料集
相同，但 action 是 9 維低階動作、mask 9 維、vector 89 維），
可直接給 `configs/il_human.yaml` 訓練；若錄影資料集不存在，
`scripts/train_il.py` 會退回 heuristic 資料集。

## 14.5 目前狀態：bag 已解，完整驗證仍未通過（2026-12-12 更新）

### Zenith bag 結論：就是標準 7-bag

公開文件查證：lemoncove/tetrio-bot-docs `Piece_RNG.md`
（https://github.com/lemoncove/tetrio-bot-docs/blob/master/Piece_RNG.md）
只列 7-bag / 14-bag / classic / pairs / total mayhem 五種；
Triangle.js（halp1/triangle，MIT，npm `@haelp/teto`，
https://github.com/halp1/triangle）的 `BagType` 另有
7+1 / 7+2 / 7+x-bag，但**沒有** `"zenith"`，只在引擎註解
提到 zenith bag 時內部 queue 最小長度由 14 變 6。
`bagtype="zenith"` 沒有公開的獨立演算法文件。

實證（用 Triangle.js 公開引擎當 oracle 重播同一批錄影）：
以標準 7-bag 重播可存活數百顆（icly 210 顆 / 72 行、
thorguy 381 顆 / 140 行），14-bag / 7+1 / 7+2 / 7+x /
classic / pairs / total mayhem 全部約 32 顆 / 0 行 top out。
結論：**zenith 的方塊順序就是標準 7-bag**（Park-Miller +
Fisher-Yates，洗牌前順序 ZLOSIJT）。先前約 20–30 顆就死，
是本專案模擬器的其他機制與官方不同，不是 bag 不同；
先前 stride/seed 的猜測是錯的（100 局 zenith 錄影都沒有
`stride` / `anchorseed` / `no_szo` 欄位，`bagtype` 全是
`"zenith"`、`openerphase` 全是 14、messiness 全相同）。

### 已修正的模擬器機制（逐顆比對 oracle 棋盤找出）

1. SDF 41 是瞬間落到底、不是重力倍率；重力 Zenith 預設
   g=0.05 格/幀，`gincrease` 是每秒增量（逐幀要除以 60）。
2. DAS 狀態跨方塊保留、左右各一份計時、最後按下的方向
   優先、cancel/DCD 語意；事件以 subframe 驅動推進
   （DAS 可在同幀 hardDrop 的 subframe 之前觸發）。
3. SRS+ kick 表舊版座標轉置（(dx,dy) 誤當 (d_row,d_col)），
   T-Spin 等靠牆 kick 落點錯誤；已依 Triangle.js 公開
   SRS+ 資料修正，含 180 度分轉換表。
4. 20G 軟降時每次移動/旋轉後都要 slam 到底（tuck 才進得去）。
5. IGE 垃圾不是立刻落下：先進 pending 佇列，消行以攻擊
   取消、沒消行才 tank（cap 8），洞欄位由 messiness RNG
   決定。攻擊量用 Zenith 近似（Single 送 1、B2B charging
   +1、combo 倍率、All Clear 送 3；Surge 未建模）。

修正後（2026-12-12 實測，含垃圾佇列）：

| 錄影 | 模擬結果 | 錄影最終統計 | 驗證 |
|---|---|---|---|
| Zenith icly `6e5261234b57` | 197 顆 / 72 行（無垃圾時 210 顆 / 72 行，與 oracle 完全一致） | 3190 顆 / 1863 行 | 未通過 |
| Zenith 前 10 名抽樣 | 29–179 顆 / 0–60 行 | 760–1605 顆 / 318–821 行 | 全部未通過 |

仍未通過的原因：Zenith 垃圾的完整規則（windup 分段、
啟動延遲、Surge、攻擊取消的精確量、洞 RNG 消耗順序）
尚未建模到逐行一致；`allspin_reversed` mod 的 4 局
（抽樣中 fluorescence / navarchofthesky / vincehd 約
29–46 顆就死，oracle 也一樣）需要 all-spin 的 kick/spin
規則。bag 本身已不是阻礙。

因此目前的處理方式不變（`scripts/replay_to_dataset.py`）：

* **驗證不通過的錄影不進 IL 資料集**——不會把錯誤的
  (state, action) 餵給模型。資料集維持 0 筆、安全閘門完整。
* 只保留每顆方塊的按鍵序列
  （`datasets/replay-human-v1/key_sequences.jsonl`，100 局
  Zenith 共 155,463 段），不含棋盤狀態，不能直接當 IL 樣本。
* 下一步若要解完整重建：對照社群工具（如 MinoMuncher）
  的垃圾處理，或先只用無垃圾模式（40L）錄影產 IL 資料。


### 14.5.1 垃圾規則第二輪（2026-12-12，公開來源）

使用者否決改用 40L（打法太固定），改查 Zenith 垃圾規則。
公開來源：TetrisWiki TETR.IO 頁（https://tetris.wiki/TETR.IO）、
IVERHANG QP2 guide（https://www.iverhang.com/guides/general-qp2-guide）、
Triangle.js @haelp/teto（MIT，https://github.com/halp1/triangle）
公開引擎的 GarbageQueue / damageCalc 語意。未碰 tetr.io
專有 minified code。

已實作（`envs/engine/human_sim.py`、`replays/ttr.py`，
測試 `tests/test_zenith_garbage.py`）：

* 攻擊分段逐段 cancel（Surge 段 -> 一般段 -> All Clear 段，
  一段穿透佇列後後續段不再取消）。
* 基礎表：Single 0（Zenith 0-combo 非 spin 送 1）、Double 1、
  Triple 2、Quad 4；Mini spin 同一般消行但計 B2B；完整
  Spin 2/4/6。All-Mini+ immobile spin 判定（T 也適用）、
  all+（allspin mod）非 T 為完整 Spin。
* B2B charging：streak 中每擊 +1；streak>=4 充 Surge
  （QP 起始 1 行、每級 +1，streak 8 = 5 行），中斷時分
  三段釋放。All Clear 送 3 行、B2B +2。
* Combo 倍率 `base*(1+0.25*combo)`，base=0 且 combo>=2 時
  `ln(1+1.25*combo)`；roundmode=rng 以小數部分機率進位
  （消耗垃圾 RNG，與 Triangle 一致）。
* Garbage special bonus：quad/spin 消到垃圾行 +1。
* Opener phase：前 14 顆且 pending >= 已送出時取消加倍。
* Windup：單次攻擊 >=8 行切 4 行一段（最多 4 段、最後段
  裝餘數），1 秒後開始、段間 0.5 秒，同時只能一個。
* Volatile：receivemultiplier / cancelmultiplier = 2
  （options 記錄，10 局）。
* 垃圾啟動延遲：options 的 `TEMP_zenith_grace`
  `[0, 3.8, 3.0, 2.3, 1.7, 1.2, 0.8, 0.5, 0.5, 0.5, 0.2]`
  推測為各樓層寬限秒數（TetrisWiki 只說「樓層越高啟動越快」
  未給數字；陣列來自錄影檔本身，屬假設），樓層以 results
  splits 換算。實測比固定 20 幀延遲大幅改善（見下）。
* Messiness：within 0.04 / change 0.1 / nosame，RNG 消耗
  順序對齊 Triangle GarbageQueue；center / timeout /
  absolute cap 參數已備（Zenith options 未記錄，預設關）。

錄影 IGE 實測（100 局）：interaction/garbage 共 13,853 筆，
`amt` 只有 1–4（送出端已切 <=4 instance），`size` 恆 1、
`ackiid` 恆 0，另有 `x`（-1..9，中央偏重）、`y`、`zthalt`
（送出者高度）、`gameid`/`iid`。Σamt 遠小於
`results.garbage.received`（中位數比 1.745，volatile 約
3.35），代表 amt 是倍率前的值（高度差倍率 / fatigue /
volatile），高度差倍率公式未公開。options 垃圾相關欄位
100 局幾乎全同，差異只來自 zenith_mods / spinbonuses。

驗證結果（2026-12-12 實測，grace 延遲 + 上述規則）：

| 錄影 | 模擬 | 期望 |
|---|---|---|
| icly `6e5261234b57` | 204 顆 / 72 行 | 3190 / 1863 |
| thorguy `020046461f77` | 228 / 80 | 1503 / 784 |
| h4y4 `05fa8b9dae9f` | 107 / 29 | 1509 / 721 |
| meditation `15423daed062` | 207 / 70 | 1605 / 778 |
| 無 mod 抽樣 10 局 | 107–317 顆 | 1153–1894 顆，全部未通過 |

參數掃描結論（8 局抽樣）：延遲越長存活越久（固定 360 幀
總顆數 2295 > grace 1600 > 20 幀 917），amt 倍率 >1 反而
更差，用 IGE `x` 當洞欄位有幫助（1757）但未證實、預設關。
無垃圾上限也只有 113–533 顆，代表分歧不只垃圾量：棋盤在
約 100–200 顆後與人類當時棋盤脫節（垃圾洞位置/進入時機、
高度差倍率、clutch clear 等 Zenith 專屬機制未公開到可逐行
重建）。**IL 資料集維持 0 筆、安全閘門不變**，不把未驗證
樣本餵給模型。

## 14.6 訓練

```bash
# 有驗證通過的錄影資料集時：
python -m scripts.train_il --config configs/il_human.yaml --epochs 30
```

目前的狀態（2026-12-12 實測）：

* `datasets/replay-human-v1` 存在但沒有任何 shard，訓練會直接報錯
  `ValueError: 資料集沒有任何 shard`——這是刻意的安全行為，
  不會用錯誤的資料默默訓出模型。
* `configs/il_human.yaml` **沒有** fallback。`datasets/heuristic-v1`
  的標籤是 80 維高階落點動作，與人類網路的 9 維低階動作頭不相容，
  退回它只會訓出錯誤的模型，所以寧可報錯。想練高階管線請用
  `configs/il.yaml`（80 維），不要混用。
* 流程驗證可用 synthetic 錄影（見 `tests/test_replay_parser.py`）：
  `python -m scripts.train_il --config configs/il_human.yaml
  --data-root /tmp/ds-synth --epochs 1` 實測可跑通（9 動作網路、
  541k 參數、checkpoint 正常存檔；26 筆樣本、1 epoch 的 top-1
  沒有意義，只是驗證流程）。

## 14.7 Tetra League 1v1 錄影（2026-12-12 實測）

找得到、抓得到；模擬器重播通過率已由 6.8% 修正到 25.0%
（與 Triangle.js oracle 相同），但仍偏向短 round，尚不足以當 IL 主來源。

* 來源：官方 Tetra Channel API `GET /users/by/league?limit=10`
  拿榜上前 10（turtle、vexsery、flyingdiarrhea、westl、blaarg、
  toraw、brzenk、kwikscoper、summ3rjoy、h4y4），再
  `GET /users/{user}/records/league/recent?limit=2` 每人 2 場，
  共 20 筆 record、19 個不重複 replayid（2 筆 stub=true）。
  `/records/league_global` 回空 entries，League 沒有全域 record 榜。
* 下載：社群 mirror `inoue.szy.lol/api/replay/{replayid}` 19/19
  成功（含 stub 的 2 場），存 `replays/league-sample/*.ttrm`
  （gitignore，不進版控），每檔 1.2–3.1 MB、共約 39 MB。
* 格式 .ttrm：`replay.rounds` 是 round 列表，每 round 2 位玩家，
  各自帶 `replay{frames, events, options, results}`。19 場共
  206 rounds / 412 player-rounds。同一 round 兩人 seed 相同、
  handling 各自不同；options 無 bagtype（預設 7-bag）、
  無 messiness 欄位，`allclear_garbage=5`、`b2bcharge_base=3`、
  `openerphase=14`、`spinbonuses="all-mini+"`、`gincrease=0.0035`。
  解析用 `replays.ttr.parse_ttrm()`，每個 player-round 拆成一個
  Replay 分別抽樣本。
* 垃圾量是實值、沒有 Zenith 的倍率黑箱：IGE 有
  `interaction/garbage`（12,337 筆，amt 1–13）與
  `interaction_confirm/garbage`（12,314 筆，Zenith 沒有 confirm）；
  `results.garbage.received / Σamt` 中位數 0.70、最大值 1.0，
  即 received 是取消後實際 tank 的量，amt 本身不用再放大
  （對照 Zenith 中位數 1.745）。
* 重播驗證（修正前，Zenith 垃圾規則沿用）：412 player-rounds
  只有 28 個（6.8%）pieces/lines 完全吻合，模擬顆數/期望顆數
  中位數 0.40。通過的都是短 round（期望顆數中位數 40.5，
  未通過 117），可抽 IL 樣本 3,857 筆。

### 14.7.1 League 機制修正（2026-12-12，Triangle.js oracle 逐顆比對）

方法：Triangle.js（@haelp/teto 4.2.8，MIT）以 League preset
（g=0.02、gincrease=0.0035/gmargin=7200、garbagemargin=10800/
garbageincrease=0.008、garbagecap=8、garbagespeed=20、lockTime=30、
combo multiplier、clutch、passthrough=zero、B2B charging at=3/
base=3、allclear 5/1、openerphase=14、roundmode=down、
garbagespecialbonus、spinbonuses=all-mini+）重播同一批錄影當
oracle，逐顆比對棋盤找第一個分歧點。Oracle 本身通過率也只有
103/412（25.0%）、中位數 0.721，代表剩餘分歧是 oracle 與真實
遊戲共享的未知機制，不是本專案獨有。公開來源：Triangle.js
原始碼/文件、TetrisWiki TETR.IO 頁。未碰 tetr.io 專有 code。

已實作（`envs/engine/human_sim.py`、`replays/ttr.py`，
測試 `tests/test_league_garbage.py`；新行為多以
`garbage_mode="league"` / `tetrio_spawn` / `garbage_netting`
等旗標開啟，預設保持既有 Zenith/PPO env 行為）：

* 重力/垃圾倍率 margin：`gmargin` 後重力才增加、
  `garbagemargin` 後攻擊倍率才增加（special bonus 不放大）。
* League 攻擊：Single 送 0（Zenith 0-combo 送 1）、無 windup
  分段；Surge streak 4 起始 4 行、streak 8 = 8 行
  （`b2bcharge_base=3` +1）；All Clear 5 行。
* IGE confirm 時機：`interaction` 只是預告，未 confirm 不可
  tank（取消仍可取消）；`interaction_confirm` 後 +20 幀
  （garbagespeed）才可 tank；tank 判定為
  confirm_frame+20 <= 鎖定幀。
* Messiness League 預設 change=1.0 / inner=0（change on
  attack：同攻擊同洞、換攻擊換洞）、nosame、roundmode=down；
  oracle 掃描 change=0.1/inner=0.04（Zenith 值）只有 13.8%。
* Passthrough netting：未 ack（ackiid）的 outgoing 攻擊逐筆
  抵銷 incoming amt，剩餘才進 pending；每段穿透/後續段各自
  記 outgoing iid。
* 出生高度（tetrio_spawn）：高一格（O 高兩格）、重力相位
  0.04 格；clutch 出生被擋且上一顆有消行時往上抬。
* handling.may20g=False 時 SDF41 軟降移動/旋轉不 slam。
* Spin 在旋轉當下判定：移動或下落（硬降/重力/軟降）清除，
  空中旋轉後硬降進洞不算 spin（T-Spin 與 immobile 皆然）。
* Lock resets（錄影模式）：每次成功移動/旋轉計 lockResets、
  旋轉另計 rotResets，掉到新最低點歸零；lockResets>=15 或
  rotResets>30 貼地強制鎖定；lock delay 嚴格大於 30 幀才鎖。
* DCD 在靠牆旋轉成功時也套用（DAS 重新充 dcd 幀），成功
  移動清除撞牆旗標；否則 ARR=0 會把旋轉後的方塊推回牆邊。
* 同幀 IGE 依事件清單順序執行（排在前一個按鍵之後）：
  hardDrop 鎖定後到的 IGE 要跟剛送出的攻擊 netting，
  不能被該次消行取消。
* SDF<41 軟降：每段至少掉 0.05*sdf 格（下限不乘 subframe，
  Triangle #fall 語意），SDF40 每段至少 2 格。

修正後（2026-12-12 實測，412 player-rounds 全驗證）：

| 指標 | 修正前 | 修正後 | Triangle oracle |
|---|---|---|---|
| pieces/lines 完全吻合 | 28/412（6.8%） | 103/412（25.0%） | 103/412（25.0%） |
| 模擬/期望顆數中位數 | 0.40 | 0.717 | 0.721 |
| 可抽 IL 樣本（僅驗證通過） | 3,857 | 20,635 | — |
| 通過 round 期望顆數中位數 | 40.5 | 51 | 51 |
| 未通過 round 期望顆數中位數 | 117 | 136 | 136 |

與 oracle 逐顆棋盤完全一致 379/412；oracle 通過而本專案
未通過 0 個。仍偏向短 round（通過中位數 51 顆 vs 未通過
136 顆），長 round 的分歧與 oracle 共享（未知機制），
所以 League 樣本目前只能當輔助來源、不能當 IL 主來源；
**安全閘門不變：只有驗證通過的 round 進資料集**。
要再提高通過率需要更多錄影量（通過的 103 個 round 已有
20,635 筆樣本）或解出 oracle 也未建模的機制。
