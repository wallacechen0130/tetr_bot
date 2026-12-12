"""人類式低階操作 Gym 環境：TetrisHuman-v0。

動作：Discrete(9)，一幀一個按鍵（見 HUMAN_ACTIONS）：
    0 left, 1 right, 2 rotate_cw, 3 rotate_ccw, 4 rotate_180,
    5 soft_drop, 6 hard_drop, 7 hold, 8 noop
不是「選好落點直接丟」：soft drop、T-spin、S-spin、tuck 全部
要靠一連串按鍵自己走出來，和真人操作一樣。

觀測：與 TetrisEnv 相同的 Dict（board / piece_onehot / hold /
next_queue / combo_b2b / garbage / stats / action_mask），差別在：
* board channel 0 包含正在下落的方塊（否則網路看不到方塊位置）；
* action_mask 是 9 維（只有 hold 會被遮蔽：每顆方塊只能 hold 一次）；
* reward 預設用「原版手感」設定（configs/reward_original.yaml）：
  死掉 -10、消 1 行 0 分、2 行 +1、3 行 +2、4 行 +4，
  combo 每級 +0.5、B2B Tetris 額外 +2。

每步 = 一幀（1/60 秒）。一局通常是數千步，PPO 需要比高階環境
更多的 timesteps；訓練前請先看 docs/06_action_space.md。

Self-play versus（human-control-il-ppo 分支）：
傳入 ``opponent_spec``（單一對手）或 ``opponent_pool``（每局從池子
隨機抽一個，見 scripts/selfplay.py 的聯盟池）時，環境內部會再跑
一個同 seed 的對手 ``HumanSimulator``，雙方逐幀操作、攻擊互送垃圾
（Zenith 攻擊經濟：B2B charging / Surge / combo 倍率 / opener /
windup，經 ``replay_garbage`` 路徑結算）、先 top out 者輸，贏家
額外 +``win_bonus``（預設 10，輸家吃原版獎勵的死亡 -10）。
對手 spec 可為 ``heuristic``（啟發式教師落點轉按鍵）、``random``、
``hard_drop``、IL ``.pt``（9 維動作頭）或 PPO ``.zip``（9 維）。
不傳 opponent 時行為與舊版完全相同（``opponent_apm`` 假想對手）。
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.config import load_config, load_yaml
from envs.engine.human_sim import (
    HUMAN_ACTION_INDEX,
    HUMAN_ACTION_NAMES,
    HumanConfig,
    HumanSimulator,
)
from envs.engine.rules import load_ruleset
from envs.gym.obs_encoder import ObservationEncoder
from envs.gym.tetris_env import AttackPacer
from envs.reward import ORIGINAL_REWARD, RewardCalculator

N_HUMAN_ACTIONS = len(HUMAN_ACTION_NAMES)
_ACT = HUMAN_ACTION_INDEX


def encode_human_obs(
    sim: HumanSimulator, encoder: ObservationEncoder
) -> dict[str, np.ndarray]:
    """把一個 HumanSimulator 的狀態編成 9 維 mask 的 Dict 觀測。

    學習者與對手共用同一份編碼，確保池子裡的舊冠軍模型看到的
    觀測格式與它訓練時完全一致。
    """

    snapshot = sim.snapshot()
    obs = encoder.encode(snapshot, np.zeros(80, dtype=np.int8))
    grid = sim.board_with_piece()
    visible = grid[grid.shape[0] - encoder.visible_rows :]
    obs["board"][0] = (visible != 0).astype(np.float32)
    mask = np.ones(N_HUMAN_ACTIONS, dtype=np.int8)
    if not sim.hold_available:
        mask[_ACT["hold"]] = 0
    obs["action_mask"] = mask
    # replay_garbage 路徑的 pending 在 _garbage_queue，不在
    # GarbageManager，snapshot.garbage_pending 會是 0；補上真值，
    # 否則網路看不到即將落下的垃圾量。
    queue = getattr(sim, "_garbage_queue", None)
    if queue:
        pending = sum(int(item[1]) for item in queue)
        obs["garbage"][0] = min(pending, 20) / 20.0
    return obs


class HeuristicKeyController:
    """啟發式教師（落點制）轉逐幀按鍵：self-play 無冠軍時的 bootstrap 對手。

    每顆方塊生成時用 HeuristicAgent.rank() 挑最佳落點，再用閉迴路
    控制逐幀走過去：先轉到目標 rotation、再左右 tap 到目標欄位、
    最後 hard_drop。tap 之間插 noop，避免被模擬器當成按住觸發 DAS
    衝到牆邊。kick/tuck 型落點無法用這套簡單控制精確重現，會落在
    附近欄位——當 bootstrap / 池子陪練對手夠用，不宣稱等同教師原落點。
    """

    def __init__(self, *, depth: int = 1) -> None:
        from agents.heuristic_agent import HeuristicAgent

        self.agent = HeuristicAgent(depth=depth)
        self._planned_pieces = -1
        self._target_rotation = 0
        self._target_left = 0
        self._want_hold = False
        self._cooldown = False  # tap 後的 noop 幀

    def reset(self) -> None:
        self._planned_pieces = -1
        self._want_hold = False
        self._cooldown = False

    def _plan(self, sim: HumanSimulator) -> None:
        from envs.engine.placement import enumerate_placements
        from envs.gym.placement import build_action_map

        placements = enumerate_placements(
            sim.board, sim.piece.kind, hold_used=False, allow_180=sim.rules.allow_180
        )
        if sim.hold_available:
            hold_kind = sim.hold
            if hold_kind is None:
                peeked = sim.bag.peek(1)
                hold_kind = peeked[0] if peeked else None
            if hold_kind is not None:
                placements.extend(
                    enumerate_placements(
                        sim.board,
                        hold_kind,
                        hold_used=True,
                        allow_180=sim.rules.allow_180,
                    )
                )
        self._planned_pieces = sim.pieces_placed
        self._want_hold = False
        if not placements:
            self._target_rotation = sim.piece.rotation
            self._target_left = sim.piece.left_column()
            return
        ranked = self.agent.rank(sim.snapshot(), build_action_map(placements))
        best = ranked[0].placement if ranked else placements[0]
        self._want_hold = bool(best.hold_used)
        self._target_rotation = int(best.rotation)
        self._target_left = int(best.left_column)

    def act(self, sim: HumanSimulator, encoder: ObservationEncoder) -> int:
        if sim.top_out:
            return _ACT["noop"]
        if self._cooldown:
            self._cooldown = False
            return _ACT["noop"]
        if self._planned_pieces != sim.pieces_placed:
            self._plan(sim)
        if self._want_hold and sim.hold_available:
            self._want_hold = False
            self._planned_pieces = -1  # hold 後換方塊，下一幀重新規劃
            return _ACT["hold"]
        rotation = int(sim.piece.rotation)
        if rotation != self._target_rotation:
            diff = (self._target_rotation - rotation) % 4
            self._cooldown = True
            if diff == 1:
                return _ACT["rotate_cw"]
            if diff == 2:
                return _ACT["rotate_180"]
            return _ACT["rotate_ccw"]
        left = sim.piece.left_column()
        if left < self._target_left:
            self._cooldown = True
            return _ACT["right"]
        if left > self._target_left:
            self._cooldown = True
            return _ACT["left"]
        return _ACT["hard_drop"]


class _PolicyKeyController:
    """IL .pt / PPO .zip 對手：用同一份觀測編碼逐幀 predict。

    訓練 env 裡的對手推論固定跑 CPU：學習者占 GPU（RTX 5050 8GB）
    做 PPO 更新，池子對手只是前向推論，放 CPU 省 VRAM 也避免多
    env 搶 GPU。挑戰賽評估（單場）可用 device="auto" 上 GPU。
    """

    def __init__(self, spec: str, *, device: str = "cpu") -> None:
        self.spec = spec
        if spec.endswith(".zip"):
            from agents.policy_agent import PPOAgent

            self.agent: Any = PPOAgent(spec, device=device)
        elif spec.endswith(".pt"):
            from agents.policy_agent import PolicyAgent

            self.agent = PolicyAgent(spec, device=None if device == "auto" else device)
        else:  # pragma: no cover - make_human_controller 已擋
            raise ValueError(f"未知的對手模型：{spec}")

    def reset(self) -> None:
        return None

    def act(self, sim: HumanSimulator, encoder: ObservationEncoder) -> int:
        obs = encode_human_obs(sim, encoder)
        # batch=1 小網路推論用多執行緒反而慢一個量級（實測 4 threads
        # 287ms/幀 vs 1 thread 11ms/幀，共享 CPU 上執行緒互搶）；
        # 推論期間限制 2 threads，結束還原，不影響 PPO 更新。
        import torch

        prev_threads = torch.get_num_threads()
        if prev_threads > 2:
            torch.set_num_threads(2)
        try:
            action = int(self.agent.act(obs, {}))
        finally:
            if prev_threads > 2:
                torch.set_num_threads(prev_threads)
        if not 0 <= action < N_HUMAN_ACTIONS:
            raise ValueError(
                f"對手模型 {self.spec} 輸出動作 {action}，不在 9 維人類動作內；"
                "池子裡只能放人類低階（Discrete 9）模型，80 維落點模型請用舊版 VersusMatch。"
            )
        return action


class _ScriptedKeyController:
    """random / hard_drop / noop 對手（smoke test 與最弱陪練）。"""

    def __init__(self, spec: str, *, seed: int = 0) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        return None

    def act(self, sim: HumanSimulator, encoder: ObservationEncoder) -> int:
        if self.spec == "random":
            return int(self.rng.integers(0, N_HUMAN_ACTIONS))
        if self.spec == "hard_drop":
            return _ACT["hard_drop"]
        return _ACT["noop"]


def make_human_controller(spec: str, *, seed: int = 0, device: str = "cpu") -> Any:
    """依 spec 建立逐幀對手控制器（heuristic/random/hard_drop/noop/.pt/.zip）。"""

    spec = str(spec)
    if spec == "heuristic":
        return HeuristicKeyController()
    if spec in ("random", "hard_drop", "noop"):
        return _ScriptedKeyController(spec, seed=seed)
    if spec.endswith((".pt", ".zip")):
        return _PolicyKeyController(spec, device=device)
    raise ValueError(
        f"未知的對手 spec：{spec}（可用 heuristic / random / hard_drop / noop / xxx.pt / xxx.zip）"
    )


class TetrisHumanEnv(gym.Env):
    """逐幀低階操作環境。"""

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        mode: str = "survival",
        seed: int | None = None,
        render_mode: str | None = None,
        reward_config: dict[str, Any] | str | None = None,
        opponent_apm: float | None = None,
        config_path: str = "configs/default.yaml",
        rules_path: str = "configs/rules_tetrio.yaml",
        max_frames: int = 60 * 180,  # 預設一局上限 3 分鐘（幀數）
        das_frames: int = 10,
        arr_frames: int = 0,
        opponent_spec: str | None = None,
        opponent_pool: list[str] | tuple[str, ...] | None = None,
        win_bonus: float = 10.0,
    ) -> None:
        super().__init__()
        self.config_data = config if config is not None else load_config(config_path)
        rules = self.config_data.get("rules")
        self.rules = rules if hasattr(rules, "visible_rows") else load_ruleset(rules_path)

        if isinstance(reward_config, str):
            reward_config = load_yaml(reward_config)
        self.reward = RewardCalculator(reward_config or dict(ORIGINAL_REWARD))

        self.mode = mode
        self.max_frames = int(max_frames)
        self.render_mode = render_mode
        self._seed = seed if seed is not None else int(self.config_data.get("seed", 0))
        # Versus 模式的假想對手：依目標 APM 送垃圾行（與 TetrisEnv 的 AttackPacer 相同）。
        self.opponent = AttackPacer(opponent_apm or 0.0, seed=self._seed)
        self._frames_since_lock = 0

        # Self-play versus：有 opponent_spec / opponent_pool 才啟動對手
        # 模擬器；兩者都沒給時維持舊行為（opponent_apm 假想對手）。
        self.opponent_pool: list[str] = [str(s) for s in (opponent_pool or [])]
        if opponent_spec:
            self.opponent_pool = [str(opponent_spec)]
        self.versus = bool(self.opponent_pool)
        self.win_bonus = float(win_bonus)
        self._opponent_rng = np.random.default_rng(self._seed + 7919)
        self._controllers: dict[str, Any] = {}
        self.opponent_spec: str | None = None
        self.opponent_sim: HumanSimulator | None = None
        self._episode_seed = self._seed - 1  # 第一次無 seed reset 用回 _seed

        time_limit = 120.0 if mode == "survival" and not self.versus else None
        target_lines = 40 if mode == "40l" else None
        self._sim_kwargs: dict[str, Any] = {
            "rules": self.rules,
            "mode": "versus" if self.versus else mode,
            "time_limit": time_limit,
            "target_lines": target_lines,
            "das_frames": das_frames,
            "arr_frames": arr_frames,
            # Versus 用 Zenith 攻擊經濟（Surge/combo 倍率/opener/windup）；
            # 單人/APM 路徑維持標準結算，不改變舊行為。
            "replay_garbage": self.versus,
        }
        self.sim = HumanSimulator(
            HumanConfig(seed=self._seed, **self._sim_kwargs),
            seed=self._seed,
        )
        if self.versus:
            self.opponent_sim = HumanSimulator(
                HumanConfig(seed=self._seed, **self._sim_kwargs),
                seed=self._seed,
            )
        self.encoder = ObservationEncoder(
            visible_rows=self.rules.visible_rows,
            cols=self.rules.cols,
            queue_rows=7,
        )
        base_space = self.encoder.observation_space()
        self.observation_space = spaces.Dict(
            {**dict(base_space.spaces), "action_mask": spaces.Box(0.0, 1.0, shape=(N_HUMAN_ACTIONS,), dtype=np.int8)}
        )
        self.action_space = spaces.Discrete(N_HUMAN_ACTIONS)
        self._mask = np.ones(N_HUMAN_ACTIONS, dtype=np.int8)

    # ------------------------------------------------------------------ 觀測
    def _refresh_mask(self) -> None:
        self._mask = np.ones(N_HUMAN_ACTIONS, dtype=np.int8)
        if not self.sim.hold_available:
            self._mask[HUMAN_ACTION_NAMES.index("hold")] = 0

    def _obs(self) -> dict[str, np.ndarray]:
        return encode_human_obs(self.sim, self.encoder)

    def action_masks(self) -> np.ndarray:
        return self._mask.astype(bool).reshape(-1)

    def _info(self, *, events: Any = None) -> dict[str, Any]:
        snapshot = self.sim.snapshot()
        elapsed = max(self.sim.elapsed, 1e-6)
        info: dict[str, Any] = {
            "snapshot": snapshot,
            "action_mask": self._mask.copy(),
            "lines_total": self.sim.lines_total,
            "lines_remaining": self.sim.lines_remaining(),
            "pieces": self.sim.pieces_placed,
            "elapsed": self.sim.elapsed,
            "frames": self.sim.frames,
            "pps": self.sim.pieces_placed / elapsed,
            "apm": self.sim.attack_sent / elapsed * 60.0,
            "attack_sent": self.sim.attack_sent,
            "garbage_received": self.sim.garbage_received,
            "top_out": self.sim.top_out,
            "mode": self.mode,
            "events": events.to_dict() if events is not None else {},
        }
        if self.versus and self.opponent_sim is not None:
            opp = self.opponent_sim
            info.update(
                {
                    "opponent_spec": self.opponent_spec,
                    "opponent_lines": opp.lines_total,
                    "opponent_pieces": opp.pieces_placed,
                    "opponent_attack_sent": opp.attack_sent,
                    "opponent_apm": opp.attack_sent / elapsed * 60.0,
                    "opponent_top_out": opp.top_out,
                    "win": bool(opp.top_out and not self.sim.top_out),
                    "loss": bool(self.sim.top_out),
                }
            )
        return info

    def _controller(self, spec: str) -> Any:
        if spec not in self._controllers:
            self._controllers[spec] = make_human_controller(
                spec, seed=self._seed + len(self._controllers)
            )
        return self._controllers[spec]

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        # SB3 DummyVecEnv 每局 reset 不帶 seed：用遞增 episode seed，
        # 否則每局方塊順序都一樣、對手抽樣也不變。
        if seed is not None:
            self._episode_seed = int(seed)
        else:
            self._episode_seed += 1
        self.sim.reset(self._episode_seed)
        self.opponent.reset()
        self._frames_since_lock = 0
        if self.versus and self.opponent_sim is not None:
            # 每局從池子隨機抽對手（不是永遠打冠軍，避免策略崩塌）；
            # 雙方同 seed = 同方塊順序，公平。
            idx = int(self._opponent_rng.integers(0, len(self.opponent_pool)))
            self.opponent_spec = self.opponent_pool[idx]
            self.opponent_sim.reset(self._episode_seed)
            self._controller(self.opponent_spec).reset()
        self._refresh_mask()
        return self._obs(), self._info()

    def step(self, action: int):
        action = int(action)
        before = self.sim.snapshot()
        events = self.sim.step_frame(action)
        self._frames_since_lock += 1
        reward, components = 0.0, {"total": 0.0}
        if events is not None:
            reward, components = self.reward.compute(events, before, self.sim.snapshot())
            if not self.versus and self.opponent.apm > 0 and not self.sim.top_out:
                dt = self._frames_since_lock / 60.0
                injected = self.opponent.attack_for(dt)
                if injected > 0:
                    self.sim.receive_garbage(injected)
            self._frames_since_lock = 0

        if self.versus and self.opponent_sim is not None and self.opponent_spec:
            opp = self.opponent_sim
            # 學習者攻擊先進對手 pending（對手消行時可取消），
            # 再推進對手一幀、把它的攻擊送回學習者。
            if events is not None and events.attack_sent > 0 and not opp.top_out:
                opp.receive_garbage_ige(int(events.attack_sent))
            if not opp.top_out and not self.sim.top_out:
                opp_action = self._controller(self.opponent_spec).act(opp, self.encoder)
                opp_events = opp.step_frame(opp_action)
                if opp_events is not None and opp_events.attack_sent > 0:
                    self.sim.receive_garbage_ige(int(opp_events.attack_sent))
            if opp.top_out and not self.sim.top_out:
                reward += self.win_bonus
                components = {**components, "win_bonus": self.win_bonus,
                              "total": float(components.get("total", 0.0)) + self.win_bonus}

        self._refresh_mask()
        terminated = bool(
            self.sim.top_out
            or self.sim.completed()
            or (self.opponent_sim is not None and self.opponent_sim.top_out)
        )
        truncated = bool(
            (not terminated)
            and (self.sim.timed_out() or self.sim.frames >= self.max_frames)
        )
        info = self._info(events=events)
        if truncated and self.versus and self.opponent_sim is not None:
            # 逾時不給勝負獎勵（避免拖時間刷分），只在 info 記錄判定。
            info["timeout_winner"] = (
                "learner"
                if self.sim.lines_total > self.opponent_sim.lines_total
                else "opponent"
                if self.opponent_sim.lines_total > self.sim.lines_total
                else None
            )
        info["reward_components"] = components
        info["reward"] = float(reward)
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        from envs.render.ascii import render_board_ascii

        if self.render_mode == "rgb_array":
            from envs.render.rgb_array import board_to_rgb

            return board_to_rgb(self.sim.board)
        return render_board_ascii(self.sim.board)

    def close(self) -> None:
        return None
