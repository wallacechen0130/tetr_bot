"""人類式低階操作模擬器：逐幀（60fps）落子狀態機。

與 ``TetrisSimulator``（一次落子 = 一個高階動作）不同，這裡的
單位是一幀、一顆按鍵：

* 每一幀先套用一個低階按鍵（左/右/旋轉/軟降/硬降/hold/不動），
  再推進重力與鎖定延遲。
* 有真實的 falling piece 狀態（row/col/rotation）、DAS/ARR、
  軟降倍率、鎖定延遲與重置次數上限。
* 鎖定後的結算（消行、T-Spin、Combo、B2B、攻擊、垃圾行）與
  ``TetrisSimulator.step_placement`` 用同一套規則，確保兩種
  環境的「遊戲」是一致的，只有「操作方式」不同。

用途：
1. ``TetrisHumanEnv`` 的核心（PPO 直接學按鍵）。
2. 重播 TETR.IO .ttr 錄影：把錄影裡的 keydown/keyup 餵進來，
   用 TETR.IO 的 seed（Park-Miller RNG）產生同樣的方塊順序，
   逐幀重建人類每一顆方塊落子前的棋盤狀態，產生 IL 資料。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from envs.engine.board import Board
from envs.engine.events import StepEvents
from envs.engine.garbage import GarbageManager
from envs.engine.piece import Piece, spawn_origin
from envs.engine.rng import ParkMillerRNG, make_bag
from envs.engine.rules import Ruleset, classify_clear
from envs.engine.simulator import GameConfig, GameSnapshot
from envs.engine.srs import hard_drop_row, try_rotate, tspin_corners

FPS = 60.0

# 低階動作（與 envs/gym/human_env.py 的 HUMAN_ACTIONS 同步）
HUMAN_ACTION_NAMES: tuple[str, ...] = (
    "left",
    "right",
    "rotate_cw",
    "rotate_ccw",
    "rotate_180",
    "soft_drop",
    "hard_drop",
    "hold",
    "noop",
)
N_HUMAN_ACTIONS = len(HUMAN_ACTION_NAMES)
HUMAN_ACTION_INDEX: dict[str, int] = {name: i for i, name in enumerate(HUMAN_ACTION_NAMES)}

# .ttr 錄影裡的按鍵名 -> 低階動作名
TTR_KEY_TO_ACTION: dict[str, str] = {
    "moveLeft": "left",
    "moveRight": "right",
    "rotateCW": "rotate_cw",
    "rotateCCW": "rotate_ccw",
    "rotate180": "rotate_180",
    "softDrop": "soft_drop",
    "hardDrop": "hard_drop",
    "hold": "hold",
}


@dataclass
class HumanConfig:
    """人類模擬器的設定（預設值對齊 TETR.IO 單人模式的常用值）。"""

    rules: Ruleset = field(default_factory=Ruleset)
    mode: str = "survival"  # survival | 40l | versus
    seed: int | None = None
    hold_enabled: bool = True
    next_count: int = 7
    time_limit: float | None = 120.0
    target_lines: int | None = None
    opponent_apm: float = 0.0
    # DAS/ARR：單位是幀（60fps），TETR.IO 的 das 可以是小數（如 3.1）。
    # TETR.IO 預設 DAS 約 10 幀、ARR 0 幀（瞬移到底）；
    # 錄影的 handling.das/arr 會覆寫這裡（見 replays/ttr.py）。
    das_frames: float = 10.0
    arr_frames: float = 0.0  # 0 = DAS 後移到牆邊
    dcd_frames: float = 0.0  # DAS cut delay：撞牆後新方塊生成時 DAS 計時被砍掉的量
    cancel_das: bool = True  # handling.cancel：放開一邊時重置另一邊的 DAS
    soft_drop_multiplier: float = 20.0
    # handling.sdf（soft drop factor）：41 = 瞬間落到底（不鎖定）；
    # 小於 41 時每幀落下 max(g * sdf, 0.05 * sdf) 格（g 為格/幀）。
    # None 時退回 soft_drop_multiplier 的舊行為（PPO 環境用）。
    sdf: float | None = None
    safelock: bool = False  # handling.safelock：鎖定延遲到期鎖定後 7 幀內忽略 hardDrop
    lock_delay_seconds: float = 0.5
    lock_delay_max_resets: int = 15
    gravity_cells_per_second: float = 20.0
    # options.gincrease：重力每幀增加的量（格/幀/幀），Zenith 約 0.0005。
    gravity_increase_per_frame: float = 0.0
    # options.gmargin：重力要過了 margin 幀才開始增加（Triangle.js
    # IncreaseTracker 語意：frame > margin 才 += gincrease/60）。
    # League gmargin=7200、gincrease=0.0035；從第 0 幀就加會讓
    # 25 秒的 round 重力變成基礎值的 5 倍以上。0 = 立刻開始（舊行為）。
    gravity_margin_frames: int = 0
    # 垃圾倍率 margin（options.garbagemargin / garbageincrease）：
    # League 10800 幀後攻擊量倍率每幀 +garbageincrease/60。
    garbage_margin_frames: int = 0
    garbage_multiplier_increase_per_frame: float = 0.0
    # "zenith"（Quick Play：Single 送 1、windup、grace 延遲）或
    # "league"（標準 versus：Single 送 0、無 windup、垃圾要等
    # interaction_confirm 後 +garbagespeed 幀才 tank、roundmode down）。
    # 預設 zenith 保持既有 versus env / selfplay 行為不變。
    garbage_mode: str = "zenith"
    clutch: bool = False  # 上一顆有消行時，出生被擋可往上抬（clutch clear）
    # TETR.IO 出生高度：location y = boardHeight + 2.04（Triangle
    # Tetromino），即方塊格子在可見區上方第 21/22 列，且重力相位
    # 只差 0.04 格就掉第一格。本專案 spawn_origin 低一格（O 低兩格，
    # 因 O 用 4x4 box），高堆疊時 DAS 會被塔擋住而與錄影分歧。
    # 預設關閉保持 PPO env 行為；錄影重播開啟。
    tetrio_spawn: bool = False
    # Passthrough netting（League passthrough=zero/consistent）：
    # 自己送出但對手還沒 ack（ackiid）的攻擊，會先在網路層抵銷
    # incoming IGE 的 amt，剩下的才進 pending 佇列（Triangle
    # IGEHandler.receive 語意）。Zenith passthrough=full 不抵銷。
    garbage_netting: bool = False
    may20g: bool = True  # handling.may20g：False 時 SDF41 軟降後移動/旋轉不 slam 到底
    bagtype: str = "7-bag"  # options.bagtype；"zenith" 經實證等同 7-bag（見 rng.py）
    no_szo: bool = False  # 單人 stride 模式：第一顆若是 S/Z/O 則跳過
    # 錄影垃圾佇列（Zenith/versus）：IGE 垃圾先進 pending，
    # 消行時以攻擊取消、沒消行時在鎖定後 tank 落下（cap 上限）。
    replay_garbage: bool = False
    garbage_cap: int = 8  # options.garbagecapmax
    garbage_speed_frames: int = 20  # 垃圾旅行/啟動延遲（幀）
    messiness_change: float = 0.1  # options.messiness_change
    messiness_inner: float = 0.04  # options.messiness_inner
    messiness_nosame: bool = True  # options.messiness_nosame
    opener_phase: int = 14  # options.openerphase：前 N 顆取消加倍
    roundmode: str = "rng"  # options.roundmode：攻擊小數進位方式
    # --- Zenith / Quick Play 垃圾規則（公開來源，2026-12-12 查證）---
    # TetrisWiki TETR.IO 頁 https://tetris.wiki/TETR.IO 與社群指南
    # https://www.iverhang.com/guides/general-qp2-guide ：
    # B2B charging（每擊 +1、streak>=4 充 Surge、QP 起始 1 行、
    # 中斷時分三段釋放）、combo 倍率 base*(1+0.25*combo)（base=0 時
    # ln(1+1.25*combo)）、All Clear 送 3 行且 B2B+2、0-combo 非 spin
    # Single 送 1、windup（單次攻擊 >=8 分 4 行一段、1 秒後開始、
    # 段間 0.5 秒）、garbage special bonus（quad/spin 消垃圾 +1）。
    # Triangle.js（MIT, https://github.com/halp1/triangle）公開引擎的
    # GarbageQueue 語意：cancel 逐段、messiness within/change 的 RNG
    # 消耗順序、opener phase 條件、tank 啟動延遲與 cap。
    spin_bonuses: str = "all-mini+"  # options.spinbonuses: all-mini+ | all+ | all-mini
    allclear_garbage: int = 3  # options.allclear_garbage
    allclear_b2b: int = 2  # options.allclear_b2b
    b2b_charge_base: int = 1  # QP Surge 起始行數（allspin_reversed 為 3+1=4，見 ttr.py）
    receive_multiplier: float = 1.0  # options.receivemultiplier（volatile=2）
    cancel_multiplier: float = 1.0  # options.cancelmultiplier（volatile=2）
    garbage_special_bonus: bool = True  # quad/spin 消到垃圾行 +1
    messiness_center: bool = False  # 洞欄位限制在中央（buffer=width//5）
    messiness_timeout_frames: int | None = None  # options.messiness_timeout（Zenith 未記錄）
    garbage_absolute_cap: int | None = None  # pending 總量上限（超過丟棄最新）
    # TEMP_zenith_grace：錄影 options 記錄的 11 元陣列，推測為各樓層
    # 垃圾啟動寬限秒數（樓層越高越快，TetrisWiki 有此敘述但未給數字；
    # 陣列本身來自錄影檔，非公開文件證實，屬假設）。None=用固定 speed。
    zenith_grace_seconds: tuple[float, ...] | None = None
    floor_split_frames: tuple[int, ...] = ()  # 到達 floor2..10 的幀（results splits 換算）
    # 實驗用：IGE amt 到實際行數的倍率（高度差倍率未公開，見 docs/14）。
    garbage_amount_multiplier: float = 1.0
    garbage_hole_from_x: bool = False  # 實驗：用 IGE x 當洞欄位（未證實）

    @classmethod
    def from_game_config(cls, cfg: GameConfig) -> HumanConfig:
        return cls(
            rules=cfg.rules,
            mode=cfg.mode,
            seed=cfg.seed,
            hold_enabled=cfg.hold_enabled,
            next_count=cfg.next_count,
            time_limit=cfg.time_limit,
            target_lines=cfg.target_lines,
            opponent_apm=cfg.opponent_apm,
            soft_drop_multiplier=cfg.rules.soft_drop_multiplier,
            lock_delay_seconds=cfg.rules.lock_delay_seconds,
            lock_delay_max_resets=cfg.rules.lock_delay_max_resets,
            gravity_cells_per_second=cfg.rules.gravity_cells_per_second,
        )


class HumanSimulator:
    """逐幀 Tetris 模擬器：一次 step_frame = 一幀 + 一個按鍵。"""

    def __init__(self, config: HumanConfig | None = None, seed: int | None = None) -> None:
        self.config = config or HumanConfig()
        self._seed = seed if seed is not None else self.config.seed
        self.reset(self._seed)

    # ------------------------------------------------------------------ 生命週期
    def reset(self, seed: int | None = None) -> None:
        self._seed = seed if seed is not None else self._seed
        self.board = Board(
            visible_rows=self.config.rules.visible_rows,
            cols=self.config.rules.cols,
            buffer_rows=self.config.rules.buffer_rows,
        )
        # 方塊順序必須用 TETR.IO 的 Park-Miller RNG，否則錄影重播會對不上。
        bag_seed = int(self._seed) if self._seed is not None else 0
        self.bag = make_bag(
            self.config.bagtype, bag_seed, queue_length=max(14, self.config.next_count + 7)
        )
        self.garbage = GarbageManager(self.config.rules.garbage, np.random.default_rng(bag_seed))
        # 錄影垃圾佇列狀態：pending = [ready_frame, amount]，洞欄位由
        # 與 bag 同 seed 的獨立 Park-Miller RNG 決定（messiness 規則）。
        self._garbage_queue: list[list[int]] = []
        self._garbage_rng = ParkMillerRNG(bag_seed)
        self._garbage_col: int | None = None
        self._garbage_col_changed = False
        self._garbage_sent = 0
        self._garbage_attack_total = 0  # 取消前攻擊總量（對照 stats.garbage.attack）
        self._garbage_cancelled_total = 0
        self._garbage_tanked_total = 0
        self._last_tank_frame: int | None = None
        self._windup_until = 0  # windup 進行中到哪一幀（同時只能一個）
        self._outgoing: list[list[int]] = []  # [iid, amount] 未 ack 的送出攻擊
        self._outgoing_iid = 0
        self._last_action_rotate = False
        self._spin_kind = "none"  # none | mini | full（最近一次鎖定）
        self.hold: str | None = None
        self.hold_available = True
        self.combo = 0
        self.b2b_chain = 0
        self.lines_total = 0
        self.pieces_placed = 0
        self.attack_sent = 0
        self.garbage_received = 0
        self.frames = 0
        self.elapsed = 0.0
        self.top_out = False
        self._lock_timer = self.config.lock_delay_seconds
        self._lock_resets = 0
        self._rot_resets = 0
        # 一顆方塊只要「貼過地」就開始跑鎖定計時；之後被旋轉踢離地面
        # 也不再重置或暫停，否則一直按旋轉就能無限拖延（TETR.IO 的
        # lock delay 是貼地起算、reset 次數有限，不會被離地重置）。
        self._lock_grounded = False
        self._piece_max_row = 0
        self._fall_acc = 0.0
        # DAS 狀態是「按鍵」的狀態、不是方塊的：跨方塊生成/hold 都保留，
        # 左右各一份計時，最後按下的方向優先（官方 lastShift 語意）。
        self._das_count: dict[int, float] = {-1: 0.0, 1: 0.0}
        self._arr_repeats: dict[int, int] = {-1: 0, 1: 0}
        self._held: set[str] = set()
        self._last_dir: int = 0  # -1 左、+1 右、0 無
        self._wall_hit = False
        self._safelock_timer = 0
        self._prev_held: set[str] = set()
        self._last_kick_index = 0  # 最近一次旋轉用的 kick（T-Spin mini 判定用）
        self._first_piece = True
        self._last_was_clear = False
        self._spawn_piece()

    # ------------------------------------------------------------------ 查詢
    @property
    def rules(self) -> Ruleset:
        return self.config.rules

    def lines_remaining(self) -> int | None:
        if self.config.target_lines is None:
            return None
        return max(0, self.config.target_lines - self.lines_total)

    def completed(self) -> bool:
        remaining = self.lines_remaining()
        return remaining == 0 if remaining is not None else False

    def timed_out(self) -> bool:
        limit = self.config.time_limit
        return limit is not None and self.elapsed >= limit

    def current_piece(self) -> Piece:
        return self.piece

    def snapshot(self) -> GameSnapshot:
        return GameSnapshot(
            board=self.board.cells.copy(),
            visible=self.board.visible.copy(),
            current=self.piece.kind,
            rotation=self.piece.rotation,
            hold=self.hold,
            hold_available=self.hold_available,
            next_queue=tuple(self.bag.peek(self.config.next_count)),
            combo=self.combo,
            b2b_chain=self.b2b_chain,
            lines_total=self.lines_total,
            pieces_placed=self.pieces_placed,
            attack_sent=self.attack_sent,
            garbage_received=self.garbage_received,
            garbage_pending=self.garbage.pending,
            elapsed=self.elapsed,
            top_out=self.top_out,
            lines_remaining=self.lines_remaining(),
        )

    def board_with_piece(self) -> np.ndarray:
        """棋盤 + 正在下落的方塊（給 observation 用，channel 0 會看到方塊）。"""

        from envs.engine.piece import PIECE_VALUE

        grid = self.board.cells.copy()
        for row, col in self.piece.cells():
            if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
                grid[row, col] = PIECE_VALUE[self.piece.kind]
        return grid

    # ------------------------------------------------------------------ 內部
    def _spawn_row_col(self, kind: str) -> tuple[int, int]:
        row, col = spawn_origin(kind, self.board.cols, self.board.buffer_rows)
        if self.config.tetrio_spawn:
            row -= 2 if kind == "O" else 1
        return row, col

    def _spawn_piece(self) -> None:
        kind = self.bag.next()
        if self._first_piece and self.config.no_szo and kind in ("S", "Z", "O"):
            kind = self.bag.next()
        self._first_piece = False
        row, col = self._spawn_row_col(kind)
        self.piece = Piece(kind, 0, row, col)
        self._lock_timer = self.config.lock_delay_seconds
        self._lock_resets = 0
        self._rot_resets = 0
        self._lock_grounded = False
        self._piece_max_row = row
        # 出生 y 小數部分 .04：差 0.04 格掉第一格。
        self._fall_acc = 0.96 if self.config.tetrio_spawn else 0.0
        self._last_kick_index = 0
        self._last_action_rotate = False
        self._apply_dcd()
        if self.board.collides(self.piece.cells()):
            if self.config.clutch and self._last_was_clear:
                # Clutch：上一顆有消行時出生位置被擋，方塊往上抬到
                # 合法位置而不是直接 top out（Triangle #considerBlockout）。
                raised = self.piece
                while raised.row > 0 and self.board.collides(raised.cells()):
                    raised = raised.moved(-1, 0)
                if not self.board.collides(raised.cells()):
                    self.piece = raised
                else:
                    self.top_out = True
            else:
                self.top_out = True

    def _apply_dcd(self, *, clear_wall: bool = True) -> None:
        """撞牆狀態下 DAS 計時被 DCD 砍一截（Triangle __internal_dcd）。

        生成/hold 時套用並清掉撞牆旗標；旋轉成功時也套用（不清除
        旗標）——靠牆旋轉後 DAS 必須重新充 dcd 幀才會再自動移動，
        否則 ARR=0 會立刻把旋轉後的方塊又推回牆邊。
        """

        if self._wall_hit and self.config.dcd_frames:
            cap = max(0.0, self.config.das_frames - self.config.dcd_frames)
            for direction in (-1, 1):
                self._das_count[direction] = min(self._das_count[direction], cap)
                self._arr_repeats[direction] = 0
        if clear_wall:
            self._wall_hit = False

    def _grounded(self) -> bool:
        return self.board.collides(self.piece.moved(1, 0).cells())

    def _reset_lock(self, *, rotate: bool = False) -> None:
        """成功移動/旋轉且在地面上時，重置鎖定延遲（有次數上限）。

        tetrio_spawn（錄影模式）改用 Triangle 語意：每次成功移動/
        旋轉都計 lockResets（上限 31）、旋轉另計 rotResets（上限 63），
        掉到新最低點時兩者歸零；lockResets >= lock_delay_max_resets
        （15）或 rotResets > 30 時貼地即強制鎖定，不再等滿 lock delay。
        """

        if self.config.tetrio_spawn:
            if self._lock_resets < 31:
                self._lock_resets += 1
            if rotate and self._rot_resets < 63:
                self._rot_resets += 1
            if self._grounded() and not self._should_force_lock():
                self._lock_timer = self.config.lock_delay_seconds
            return
        if not self._grounded():
            return
        if self._lock_resets >= self.config.lock_delay_max_resets:
            return
        self._lock_resets += 1
        self._lock_timer = self.config.lock_delay_seconds

    def _should_force_lock(self) -> bool:
        return (
            self._lock_resets >= self.config.lock_delay_max_resets
            or self._rot_resets > self.config.lock_delay_max_resets + 15
        )

    def _note_piece_row(self) -> None:
        if self.piece.row > self._piece_max_row:
            self._piece_max_row = self.piece.row
            if self.config.tetrio_spawn:
                self._lock_resets = 0
                self._rot_resets = 0

    def _is_20g(self) -> bool:
        """軟降 SDF 41（或重力本身夠大）時方塊貼地滑行。"""

        return (
            "soft_drop" in self._held
            and (self.config.sdf or 0) >= 41
            and self.config.may20g
        )

    def _slam_if_20g(self) -> None:
        if self._is_20g():
            self.piece = hard_drop_row(self.board, self.piece)
            self._fall_acc = 0.0

    def _try_move(self, d_col: int) -> bool:
        candidate = self.piece.moved(0, d_col)
        if self.board.collides(candidate.cells()):
            self._wall_hit = True
            return False
        self.piece = candidate
        self._last_action_rotate = False
        if self.config.tetrio_spawn:
            self._wall_hit = False  # 成功移動清除撞牆旗標（Triangle shift）
        self._slam_if_20g()
        self._reset_lock()
        return True

    def _try_rotate(self, direction: int) -> bool:
        rotated, _kick = try_rotate(self.board, self.piece, direction, allow_180=self.rules.allow_180)
        if rotated is None:
            return False
        self.piece = rotated
        self._last_action_rotate = True
        self._last_kick_index = int(_kick)
        self._slam_if_20g()
        if self.config.tetrio_spawn:
            self._apply_dcd(clear_wall=False)
        self._reset_lock(rotate=True)
        return True

    def _apply_hold(self) -> bool:
        if not self.config.hold_enabled or not self.hold_available:
            return False
        if self.hold is None:
            self.hold = self.piece.kind
            kind = self.bag.next()
        else:
            self.hold, kind = self.piece.kind, self.hold
        self.hold_available = False
        row, col = self._spawn_row_col(kind)
        self.piece = Piece(kind, 0, row, col)
        self._lock_timer = self.config.lock_delay_seconds
        self._lock_resets = 0
        self._rot_resets = 0
        self._lock_grounded = False
        self._piece_max_row = row
        self._fall_acc = 0.96 if self.config.tetrio_spawn else 0.0
        self._apply_dcd()
        if self.board.collides(self.piece.cells()):
            self.top_out = True
        return True

    def _lock_piece(self) -> StepEvents:
        """鎖定目前方塊並結算（與 TetrisSimulator.step_placement 相同規則）。"""

        piece = self.piece
        prev_holes = self.board.holes()
        prev_height = self.board.max_height()
        self.board.lock_piece(piece.kind, piece.cells())

        tspin = False
        tspin_mini = False
        spin_kind = "none"
        if piece.kind == "T" and piece.rotation != 0 and self._last_action_rotate:
            # Spin 在旋轉當下判定（Triangle lastSpin）：空中旋轉後
            # 硬降/下落進 T 洞不算 T-Spin，貼地旋轉才算。移動與
            # 下落都會清除 _last_action_rotate。
            filled, front = tspin_corners(self.board, piece)
            if filled >= 3:
                tspin = True
                # 與 TetrisSimulator 相同：面向角未滿 2 且非第 5 號 kick 即為 mini。
                tspin_mini = front < 2 and self._last_kick_index != 4
                spin_kind = "mini" if tspin_mini else "full"
        if spin_kind == "none" and self._last_action_rotate and piece.kind != "O":
            # All-Mini / All-Mini+：immobile spin（四向都移不動）。
            # TetrisWiki: 非 T 為 Mini、all-mini+ 時 T 也可用 immobile 判定；
            # all+（allspin mod）非 T 為完整 Spin。Mini 不加攻擊、但計 B2B。
            immobile = all(
                self.board.collides(piece.moved(dr, dc).cells())
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            if immobile:
                bonuses = self.config.spin_bonuses
                if piece.kind == "T":
                    spin_kind = "mini" if bonuses == "all-mini+" else "none"
                elif bonuses == "all+":
                    spin_kind = "full"
                elif bonuses in ("all-mini", "all-mini+"):
                    spin_kind = "mini"
                if spin_kind != "none":
                    tspin = True
                    tspin_mini = spin_kind == "mini"
        self._spin_kind = spin_kind

        from envs.engine.board import GARBAGE_VALUE as _GV

        garbage_rows_cleared = sum(
            1
            for row in self.board.full_rows()
            if bool((self.board.cells[row] == _GV).any())
        )
        cleared_rows = self.board.clear_lines()
        lines = len(cleared_rows)
        perfect_clear = lines > 0 and self.board.is_perfect_clear()
        clear_type = classify_clear(lines, tspin=tspin, mini=tspin_mini)

        prev_combo = self.combo
        prev_b2b = self.b2b_chain
        if lines > 0:
            self.combo += 1
            if perfect_clear and self.config.replay_garbage:
                # Zenith All Clear：B2B +2（options.allclear_b2b），不中斷 streak。
                self.b2b_chain += self.config.allclear_b2b
            elif clear_type.is_difficult:
                self.b2b_chain += 1
            else:
                self.b2b_chain = 0
        else:
            self.combo = 0

        if self.config.replay_garbage:
            attack_out, attack_offset, garbage_applied = self._settle_replay_garbage(
                clear_type,
                lines=lines,
                prev_combo=prev_combo,
                prev_b2b=prev_b2b,
                perfect_clear=perfect_clear,
                spin_kind=spin_kind,
                garbage_rows_cleared=garbage_rows_cleared,
                hard_drop=getattr(self, "_locking_hard_drop", False),
            )
        else:
            attack = self.rules.attack_for(
                clear_type, combo=self.combo, b2b_chain=self.b2b_chain, perfect_clear=perfect_clear
            )
            attack_offset, attack_out = self.garbage.offset(attack)
            self.garbage.advance(1)
            garbage_applied = self.garbage.apply(self.board)
        self.attack_sent += attack_out

        self.lines_total += lines
        self.pieces_placed += 1

        new_holes = self.board.holes()
        new_height = self.board.max_height()

        self.hold_available = True
        self._last_was_clear = lines > 0
        self._spawn_piece()
        events = StepEvents(
            clear_type=clear_type,
            lines_cleared=lines,
            tspin=tspin,
            tspin_mini=tspin_mini,
            combo=self.combo if lines > 0 else 0,
            b2b_chain=self.b2b_chain,
            b2b_active=self.b2b_chain >= 2,
            perfect_clear=perfect_clear,
            attack_sent=attack_out,
            attack_offset=attack_offset,
            garbage_received=garbage_applied,
            garbage_applied=garbage_applied,
            used_hold=False,
            top_out=self.top_out,
            rows_increased=max(0, new_height - prev_height),
            holes_created=max(0, new_holes - prev_holes),
        )
        return events

    # ------------------------------------------------------------------ 錄影垃圾佇列
    def _floor_at_frame(self, frame: int) -> int:
        """依 results splits 換算的樓層到達幀估計目前樓層（1..10）。"""

        floor = 1
        for split in self.config.floor_split_frames:
            if frame >= split:
                floor += 1
        return min(floor, 10)

    def _garbage_delay_frames(self, frame: int) -> int:
        grace = self.config.zenith_grace_seconds
        if grace:
            floor = self._floor_at_frame(frame)
            if floor < len(grace):
                return int(round(grace[floor] * FPS))
        return int(self.config.garbage_speed_frames)

    def receive_garbage_ige(
        self,
        amount: int,
        *,
        frame: int | None = None,
        hole_x: int | None = None,
        iid: int | None = None,
        ackiid: int | None = None,
    ) -> None:
        """IGE 垃圾進 pending 佇列。

        錄影 IGE interaction/garbage 的 amt 只有 1..4（攻擊在送出端
        已切成 <=4 的 instance），但 results.garbage.received 遠大於
        Σamt（100 局中位數比 1.745），代表 amt 是倍率前的值：高度差
        倍率 / fatigue / volatile receivemultiplier 會放大。volatile 的
        receivemultiplier=2 記錄在 options；高度差倍率公式未公開，
        garbage_amount_multiplier 是實驗參數（預設 1，不假裝已知）。

        單次攻擊 >=8 行觸發 windup：切成 4 行一段（最多 4 段、最後
        一段裝餘數），1 秒後開始進、段間 0.5 秒，同時只能一個 windup
        （TetrisWiki / IVERHANG QP2 guide）。一般攻擊則在 grace
        （TEMP_zenith_grace，依樓層）後啟動，continuous entry 逐行 tank。
        """

        if amount <= 0:
            return
        if self.config.garbage_netting and ackiid is not None:
            # 未 ack 的 outgoing 逐筆抵銷 incoming（iid <= ackiid 已 ack 跳過）。
            remaining = int(amount)
            kept: list[list[int]] = []
            for out_iid, out_amount in self._outgoing:
                if out_iid <= ackiid or remaining <= 0:
                    kept.append([out_iid, out_amount])
                    continue
                deducted = min(out_amount, remaining)
                out_amount -= deducted
                remaining -= deducted
                if out_amount > 0:
                    kept.append([out_iid, out_amount])
            self._outgoing = kept
            amount = remaining
            if amount <= 0:
                return
        at = self.frames if frame is None else int(frame)
        scaled = (
            float(amount)
            * self.config.receive_multiplier
            * self.config.garbage_amount_multiplier
        )
        total = self._round_attack(scaled)
        if total <= 0:
            return
        self.garbage_received += total
        delay = self._garbage_delay_frames(at)
        if self.config.garbage_mode == "league":
            # League：interaction 只是預告，垃圾在 interaction_confirm
            # 之前不可 tank（Triangle 把 frame 設成 MAX_SAFE_INTEGER -
            # speed，confirm 才改成 confirm 幀；tank 判定是
            # frame + speed <= 鎖定幀）。取消仍可取消未 confirm 的量。
            # 沒有 confirm 的（round 結束前）永遠不 tank。
            self._garbage_queue.append(
                [10**9, total, hole_x if hole_x is not None else -999, iid if iid is not None else -1]
            )
        elif total >= 8:
            # Windup 分段：4,4,4,餘數（例 9->4+4+1、21->4+4+4+9）。
            portions: list[int] = []
            rest = total
            while rest > 0 and len(portions) < 3:
                portions.append(min(4, rest))
                rest -= portions[-1]
            if rest > 0:
                portions.append(rest)
            start = max(at + 60, self._windup_until)  # 1 秒後開始
            for i, portion in enumerate(portions):
                self._garbage_queue.append(
                    [start + i * 30, portion, hole_x if hole_x is not None else -999, iid if iid is not None else -1]
                )
            self._windup_until = start + len(portions) * 30
        else:
            self._garbage_queue.append(
                [at + delay, total, hole_x if hole_x is not None else -999, iid if iid is not None else -1]
            )
        # Absolute cap：pending 超過上限時從最新（尾端）丟棄。
        cap = self.config.garbage_absolute_cap
        if cap is not None:
            excess = sum(item[1] for item in self._garbage_queue) - cap
            while excess > 0 and self._garbage_queue:
                take = min(excess, self._garbage_queue[-1][1])
                self._garbage_queue[-1][1] -= take
                excess -= take
                if self._garbage_queue[-1][1] <= 0:
                    self._garbage_queue.pop()

    def _record_outgoing(self, amount: int) -> None:
        if amount <= 0 or not self.config.garbage_netting:
            return
        self._outgoing_iid += 1
        self._outgoing.append([self._outgoing_iid, int(amount)])

    def confirm_garbage_ige(self, iid: int, *, frame: int) -> bool:
        """interaction_confirm：該筆垃圾從 confirm 幀起算 garbagespeed 後可 tank。"""

        for item in self._garbage_queue:
            if len(item) > 3 and item[3] == iid and item[0] >= 10**9:
                item[0] = int(frame) + int(self.config.garbage_speed_frames)
                return True
        return False

    def _garbage_multiplier(self) -> float:
        over = max(0, self.frames - self.config.garbage_margin_frames)
        return 1.0 + self.config.garbage_multiplier_increase_per_frame * over

    def _reroll_garbage_col(self) -> int:
        # Triangle GarbageQueue.#reroll_column 語意：nosame 時在
        # width-1 個位置抽一個，>= 上一欄就 +1 跳過（只消耗一次 RNG，
        # 且分佈與「從剩餘欄位均勻抽」相同但映射不同，必須對齊）。
        width = self.board.cols
        buffer = round(width / 5) if self.config.messiness_center else 0
        if self.config.messiness_nosame and self._garbage_col is not None:
            col = buffer + int(
                self._garbage_rng.next_float() * (width - 1 - 2 * buffer)
            )
            if col >= self._garbage_col:
                col += 1
        else:
            col = buffer + int(
                self._garbage_rng.next_float() * (width - 2 * buffer)
            )
        self._garbage_col = col
        return col

    def _round_attack(self, value: float) -> int:
        import math

        floored = math.floor(value)
        if floored == value or self.config.roundmode != "rng":
            return int(floored)
        return int(floored + (1 if self._garbage_rng.next_float() < value - floored else 0))

    def _zenith_attack_segments(
        self,
        clear_type: Any,
        *,
        lines: int,
        prev_combo: int,
        prev_b2b: int,
        perfect_clear: bool,
        spin_kind: str = "none",
        garbage_rows_cleared: int = 0,
    ) -> list[int]:
        """Zenith 攻擊分段（逐段 cancel，順序：Surge 段 -> 一般段 -> All Clear 段）。

        公開規則（TetrisWiki TETR.IO / Triangle.js damageCalc）：
        * 基礎：Single 0（Zenith 0-combo 非 spin 為 1）、Double 1、
          Triple 2、Quad 4；Mini spin 同一般消行（不加成、計 B2B）；
          完整 Spin Single/Double/Triple = 2/4/6。
        * B2B charging：streak 中每擊 +1；streak>=4 充 Surge
          （QP 起始 b2b_charge_base 行、每級 +1），中斷時全量分三段
          釋放（round(total/3), round(total/3), 餘數）。
        * Combo 倍率 base*(1+0.25*combo)；base=0 且 combo>=2 時
          ln(1+1.25*combo)；roundmode=rng 以小數部分為機率進位。
        * Garbage special bonus：quad/spin 消到垃圾行 +1（不受倍率）。
        * All Clear：獨立一段送 allclear_garbage（Zenith=3）行。
        * cancelmultiplier（volatile=2）放大取消量。
        """

        import math

        if lines <= 0:
            return []
        if spin_kind == "full":
            base = float({1: 2, 2: 4, 3: 6, 4: 4}.get(lines, 4))
        elif spin_kind == "mini":
            base = float({1: 0, 2: 1, 3: 2, 4: 4}.get(lines, 4))
        else:
            base = float({1: 0, 2: 1, 3: 2, 4: 4}.get(lines, 4))
            if lines == 1 and prev_combo == 0 and self.config.garbage_mode == "zenith":
                base = 1.0  # Zenith 0-combo Single 送 1（League Single 送 0）
        difficult = clear_type.is_difficult or spin_kind != "none" or lines >= 4
        segments: list[int] = []
        # Surge：B2B 中斷（這次消行非 difficult 且非 All Clear）時釋放。
        if not difficult and not perfect_clear and prev_b2b >= 4:
            # League：streak 4 起始 Surge 4 行（b2bcharge_base=3，+1）、
            # streak 8 = 8 行；QP 起始 1 行。倍率 margin 後 floor 放大。
            surge = int(
                (prev_b2b - 4 + self.config.b2b_charge_base)
                * self._garbage_multiplier()
            )
            if surge > 0:
                third = round(surge / 3)
                segments.extend([third, third, surge - 2 * third])
        if prev_b2b > 0 and (difficult or perfect_clear):
            base += 1.0  # B2B charging 每擊 +1
        combo = max(0, prev_combo)
        value = base
        if combo > 0:
            value = base * (1.0 + 0.25 * combo)
            if combo > 1:
                value = max(math.log(1.0 + 1.25 * combo), value)
        value *= self._garbage_multiplier()
        if (
            self.config.garbage_special_bonus
            and garbage_rows_cleared > 0
            and (spin_kind != "none" or lines >= 4)
        ):
            value += 1.0  # special bonus 不受垃圾倍率放大（Triangle 語意）
        value *= self.config.cancel_multiplier
        segments.append(self._round_attack(value))
        if perfect_clear:
            segments.append(
                self._round_attack(
                    self.config.allclear_garbage
                    * self._garbage_multiplier()
                    * self.config.cancel_multiplier
                )
            )
        return [seg for seg in segments if seg > 0]

    def _cancel_segment(self, amount: int) -> tuple[int, int]:
        """以一段攻擊取消 pending（Triangle GarbageQueue.cancel 語意）。

        Opener phase：前 opener_phase 顆內、且 pending 總量 >= 已送出
        總量時，取消量加倍（多取消 amount 行）。逐行從佇列頭取消；
        一整段佇列攻擊被取消完時擲 messiness_change，成功則換洞欄位。
        回傳 (剩餘送出, 實際取消)。
        """

        pending_total = sum(item[1] for item in self._garbage_queue)
        extra = 0
        if (
            self.pieces_placed + 1 <= self.config.opener_phase
            and pending_total >= self._garbage_sent
        ):
            extra = amount
        send = amount
        cancelled = 0
        while (send > 0 or extra > 0) and self._garbage_queue:
            self._garbage_queue[0][1] -= 1
            cancelled += 1
            if self._garbage_queue[0][1] <= 0:
                self._garbage_queue.pop(0)
                if self._garbage_rng.next_float() < self.config.messiness_change:
                    self._reroll_garbage_col()
                    self._garbage_col_changed = True
            if send > 0:
                send -= 1
            else:
                extra -= 1
        self._garbage_sent += send
        self._garbage_cancelled_total += cancelled
        return send, cancelled

    def _settle_replay_garbage(
        self,
        clear_type: Any,
        *,
        lines: int,
        prev_combo: int,
        prev_b2b: int,
        perfect_clear: bool,
        spin_kind: str = "none",
        garbage_rows_cleared: int = 0,
        hard_drop: bool = False,
    ) -> tuple[int, int, int]:
        """消行逐段取消 pending、沒消行 tank 落下。回傳 (送出, 取消, 落下)。"""

        from envs.engine.board import GARBAGE_VALUE

        if lines > 0:
            segments = self._zenith_attack_segments(
                clear_type,
                lines=lines,
                prev_combo=prev_combo,
                prev_b2b=prev_b2b,
                perfect_clear=perfect_clear,
                spin_kind=spin_kind,
                garbage_rows_cleared=garbage_rows_cleared,
            )
            self._garbage_attack_total += sum(segments)
            total_send = 0
            total_cancelled = 0
            for idx, segment in enumerate(segments):
                send, cancelled = self._cancel_segment(segment)
                total_send += send
                total_cancelled += cancelled
                if send > 0:
                    self._record_outgoing(send)
                    # 這段已穿透佇列，後續段不再取消（Triangle 語意）。
                    rest = segments[idx + 1 :]
                    total_send += sum(rest)
                    self._garbage_sent += sum(rest)
                    for rest_segment in rest:
                        self._record_outgoing(rest_segment)
                    break
            return total_send, total_cancelled, 0

        # 沒消行：tank 已啟動的垃圾（continuous entry 逐行），最多 cap 行。
        # 啟動判定：ready_frame <= 鎖定幀。step_events 先把 frames 加一
        # 再處理該幀事件，所以鎖定幀是 frames-1（hard drop 與 lock
        # delay 相同；Triangle 是 confirm_frame+speed <= lock_frame）。
        self._garbage_queue.sort(key=lambda item: item[0])
        timeout = self.config.messiness_timeout_frames
        if (
            timeout is not None
            and self._last_tank_frame is not None
            and self.frames >= self._last_tank_frame + timeout
        ):
            self._reroll_garbage_col()
            self._garbage_col_changed = True
        applied = 0
        while applied < self.config.garbage_cap and self._garbage_queue:
            ready = self._garbage_queue[0][0]
            if ready > self.frames - 1:
                break
            self._garbage_queue[0][1] -= 1
            hole_x = self._garbage_queue[0][2] if len(self._garbage_queue[0]) > 2 else -999
            if self.config.garbage_hole_from_x and 0 <= hole_x < self.board.cols:
                col = int(hole_x)
                self._garbage_col = col
            else:
                col = self._garbage_col
                if (
                    col is None
                    or self._garbage_rng.next_float() < self.config.messiness_inner
                ) and not self._garbage_col_changed:
                    col = self._reroll_garbage_col()
                    self._garbage_col_changed = True
            self.board.add_garbage_row(int(col), value=GARBAGE_VALUE)
            applied += 1
            self._garbage_col_changed = False
            if self._garbage_queue[0][1] <= 0:
                self._garbage_queue.pop(0)
                if self._garbage_rng.next_float() < self.config.messiness_change:
                    self._reroll_garbage_col()
                    self._garbage_col_changed = True
        if applied:
            self._last_tank_frame = self.frames
            self._garbage_tanked_total += applied
        return 0, 0, applied

    def receive_garbage(self, amount: int) -> int:
        received = self.garbage.receive(amount)
        self.garbage_received += received
        return received

    # ------------------------------------------------------------------ 逐幀
    def step_frame(self, action: int | str | None) -> StepEvents | None:
        """推進一幀（1/60 秒），action 是本幀按下的單一按鍵（Gym 用）。

        連續多幀按同一個方向鍵會被視為「按住」：第一幀移一格，
        超過 DAS 幀後依 ARR 自動重複（ARR=0 時移到牆邊）。
        回傳鎖定時產生的 StepEvents，否則回傳 None。
        """

        if isinstance(action, str):
            action = HUMAN_ACTION_INDEX[action]
        action = int(action) if action is not None else HUMAN_ACTION_INDEX["noop"]
        name = HUMAN_ACTION_NAMES[action] if 0 <= action < N_HUMAN_ACTIONS else "noop"
        held = {name} if name in ("left", "right", "soft_drop") else set()
        events: list[tuple[float, str, str, bool]] = []
        for released_name in sorted(self._prev_held - held):
            events.append((0.0, "keyup", released_name, False))
        # 連續同方向 = 按住，只有第一幀是 keydown（tap 移一格 + DAS 起算）。
        if name != "noop" and not (name in held and name in self._prev_held):
            events.append((0.0, "keydown", name, False))
        result = self.step_events(events)
        self._prev_held = set(held)
        return result

    def step_held(
        self,
        pressed: set[str],
        held: set[str],
        *,
        pressed_ordered: list[str] | None = None,
        released: list[str] | None = None,
    ) -> StepEvents | None:
        """推進一幀（簡化版介面，事件都視為 subframe 0）。

        錄影重播請用 ``step_events`` 帶 subframe，DAS 才能在
        同一幀 hardDrop 之前正確觸發。
        """

        ordered = pressed_ordered if pressed_ordered is not None else sorted(pressed)
        events: list[tuple[float, str, str, bool]] = [
            (0.0, "keyup", name, False) for name in (released or [])
        ]
        events.extend((0.0, "keydown", name, False) for name in ordered)
        # 簡化介面的 held 是權威狀態（呼叫端自己維護）。
        self._held = set(held)
        return self.step_events(events, sync_held=False)

    def step_events(
        self,
        events: list[tuple],
        *,
        sync_held: bool = True,
    ) -> StepEvents | None:
        """推進一幀，events = [(subframe, "keydown"/"keyup", 動作名, hoisted)]。

        kind="ige" 的事件可帶第五個元素 callback(sim)，在該 subframe
        依原始順序執行——同幀 IGE 與 hardDrop 的先後會影響垃圾
        netting/cancel（IGE 在鎖定後到達時，要跟鎖定剛送出的攻擊
        netting，而不是被該次消行取消）。

        官方引擎是 subframe 驅動的：DAS 計時、重力、鎖定延遲都
        隨時間連續推進，keydown/keyup 在各自的 subframe 插入。
        例如 DAS 5、moveRight 在 frame 161 subframe 0.2 按下，
        DAS 會在 frame 166 subframe 0.2 觸發移到牆邊，趕在
        同幀 subframe 0.9 的 hardDrop 之前鎖定。把事件壓成
        「整幀先套按鍵再算 DAS」會錯過這種落點。

        回傳本幀最後一次鎖定的 StepEvents（可能一幀鎖兩顆）。
        """

        if self.top_out:
            return None
        self.frames += 1
        self.elapsed = self.frames / FPS
        if self._safelock_timer > 0:
            self._safelock_timer -= 1
        lock_events: list[StepEvents] = []
        current = 0.0
        for event in sorted(events, key=lambda e: e[0]):
            subframe, kind, name, hoisted = event[:4]
            subframe = min(1.0, max(0.0, float(subframe)))
            if subframe > current:
                self._advance_time(subframe - current, lock_events)
                current = subframe
            if self.top_out:
                break
            if kind == "ige":
                if len(event) > 4 and callable(event[4]):
                    event[4](self)
            elif kind == "keydown":
                if sync_held:
                    self._held.add(name)
                self._apply_keydown(name, hoisted, lock_events)
            elif kind == "keyup":
                if sync_held:
                    self._held.discard(name)
                self._apply_keyup(name)
            if self.top_out:
                break
        if not self.top_out and current < 1.0:
            self._advance_time(1.0 - current, lock_events)
        self._prev_held = set(self._held)
        return lock_events[-1] if lock_events else None

    def _apply_keydown(
        self, name: str, hoisted: bool, lock_events: list[StepEvents]
    ) -> None:
        if name in ("left", "right"):
            direction = -1 if name == "left" else 1
            self._last_dir = direction
            # hoisted = 按鍵在方塊生成前就被「提前」註冊，DAS 預充到 das-dcd。
            self._das_count[direction] = (
                max(0.0, self.config.das_frames - self.config.dcd_frames) if hoisted else 0.0
            )
            self._arr_repeats[direction] = 0
            self._try_move(direction)
        elif name in ("rotate_cw", "rotate_ccw", "rotate_180"):
            self._try_rotate({"rotate_cw": 1, "rotate_ccw": -1, "rotate_180": 2}[name])
        elif name == "hold":
            self._apply_hold()
        elif name == "hard_drop":
            if self._safelock_timer > 0:
                return
            dropped = hard_drop_row(self.board, self.piece)
            if dropped.row > self.piece.row:
                # Spin 在旋轉當下判定，下落會清除（Triangle lastSpin 語意）：
                # 空中旋轉後硬降進洞不算 spin，貼地旋轉後硬降才算。
                self._last_action_rotate = False
            self.piece = dropped
            self._locking_hard_drop = True
            try:
                lock_events.append(self._lock_piece())
            finally:
                self._locking_hard_drop = False

    def _apply_keyup(self, name: str) -> None:
        direction = {"left": -1, "right": 1}.get(name)
        if direction is None:
            return
        self._das_count[direction] = 0.0
        self._arr_repeats[direction] = 0
        other = -direction
        other_name = "right" if other == 1 else "left"
        if other_name in self._held:
            self._last_dir = other
            if self.config.cancel_das:
                self._das_count[other] = 0.0
                self._arr_repeats[other] = 0

    def _advance_time(self, delta: float, lock_events: list[StepEvents]) -> None:
        """推進 delta 幀的時間：DAS/ARR、重力/軟降、鎖定延遲。"""

        if delta <= 0 or self.top_out:
            return
        # --- DAS/ARR（最後按下的方向優先，計時跨方塊保留）---
        active_name = {1: "right", -1: "left"}.get(self._last_dir)
        if active_name is not None and active_name in self._held:
            direction = self._last_dir
            self._das_count[direction] += delta
            if self._das_count[direction] >= self.config.das_frames:
                arr = max(0.0, self.config.arr_frames)
                if arr == 0:
                    while self._try_move(direction):
                        pass
                else:
                    repeats = int(
                        (self._das_count[direction] - self.config.das_frames) // arr
                    ) + 1
                    while self._arr_repeats[direction] < repeats:
                        self._arr_repeats[direction] += 1
                        if not self._try_move(direction):
                            break
        # --- 重力 / 軟降 ---
        row_before_fall = self.piece.row
        gravity_cpf = self.config.gravity_cells_per_second / FPS
        gravity_cpf += self.config.gravity_increase_per_frame * max(
            0, self.frames - self.config.gravity_margin_frames
        )
        if "soft_drop" in self._held and self.config.sdf is not None:
            if self.config.sdf >= 41:
                # SDF 41 = 瞬間落到底（不鎖定），不是倍率。
                self.piece = hard_drop_row(self.board, self.piece)
                self._fall_acc = 0.0
            elif self.config.tetrio_spawn:
                # Triangle #fall：fall = g*subframe*sdf，再與
                # 0.05*sdf 取 max（下限不乘 subframe）。SDF 40 時
                # 每段至少掉 2 格，一幀被事件切成多段就掉多次；
                # 用 *delta 會慢一格，靠牆/地面旋轉 kick 跟著錯。
                self._fall_acc += max(
                    gravity_cpf * self.config.sdf * delta,
                    0.05 * self.config.sdf,
                )
            else:
                self._fall_acc += max(
                    gravity_cpf * self.config.sdf, 0.05 * self.config.sdf
                ) * delta
        elif "soft_drop" in self._held:
            self._fall_acc += gravity_cpf * self.config.soft_drop_multiplier * delta
        else:
            self._fall_acc += gravity_cpf * delta
        while self._fall_acc >= 1.0:
            self._fall_acc -= 1.0
            candidate = self.piece.moved(1, 0)
            if self.board.collides(candidate.cells()):
                self._fall_acc = 0.0
                break
            self.piece = candidate
        if self.piece.row > row_before_fall:
            self._last_action_rotate = False
            self._note_piece_row()
        # --- 鎖定延遲 ---
        # 貼地一次就啟動計時；之後被旋轉 kick 頂離地面也不重置、不暫停，
        # 只有「成功移動/旋轉且在地面、且 reset 次數還沒用完」才算一次
        # reset（見 _reset_lock）。reset 用完 → 貼地即鎖，跟轉不轉無關。
        grounded = self._grounded()
        if grounded:
            self._lock_grounded = True
        if self._lock_grounded:
            if grounded and self._should_force_lock():
                if self.config.safelock:
                    self._safelock_timer = 7
                lock_events.append(self._lock_piece())
            else:
                self._lock_timer -= delta / FPS
                # Triangle locking > lockTime（嚴格大於）：剛好滿 30 幀
                # 還不鎖，下一幀才鎖。錄影模式用 <0，非錄影維持 <=0。
                expired = (
                    self._lock_timer < -1e-9
                    if self.config.tetrio_spawn
                    else self._lock_timer <= 0
                )
                if grounded and expired:
                    if self.config.safelock:
                        self._safelock_timer = 7
                    lock_events.append(self._lock_piece())
        else:
            self._lock_timer = self.config.lock_delay_seconds

    def receive_garbage_at(self, amount: int, hole_col: int) -> int:
        """直接落下指定洞位置的垃圾行（TETR.IO 錄影 IGE 事件用）。

        錄影的 IGE garbage 事件直接給了行數與洞的欄位，比 GarbageManager
        的隨機洞更準；這裡繞過 pending 佇列、立即落下。
        """

        from envs.engine.board import GARBAGE_VALUE

        amount = int(amount)
        for _ in range(amount):
            self.board.add_garbage_row(hole_col, value=GARBAGE_VALUE)
        self.garbage_received += amount
        return amount

    # ------------------------------------------------------------------ 批次
    def step_frames(self, actions: list[int | str]) -> list[StepEvents]:
        """連續推進多幀，回傳期間所有鎖定事件（錄影重播用）。"""

        events: list[StepEvents] = []
        for action in actions:
            event = self.step_frame(action)
            if event is not None:
                events.append(event)
            if self.top_out:
                break
        return events
