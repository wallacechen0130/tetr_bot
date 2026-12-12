"""PPO 自我對戰（self-play）聯賽：冠軍 vs 挑戰者，只在離線模擬器裡打。

用法：
    # 人類低階 PPO（Discrete 9）對現任冠軍打 20 局，勝率夠高就晉升
    python -m scripts.selfplay --challenger checkpoints/ppo-human/final.zip --games 20
    # 挑戰者對池子裡隨機一個舊冠軍
    python -m scripts.selfplay --challenger checkpoints/ppo-human/final.zip --opponent pool --games 20
    # 兩個啟發式 agent（舊版落點制）打一局看看
    python -m scripts.selfplay --challenger heuristic --champion heuristic --games 5 --max-pieces 20

訓練接線在 scripts/train_ppo.py --selfplay：每訓一個 chunk 就自動
跑這裡的挑戰賽，訓練對手每局從池子隨機抽（見 docs/15_selfplay.md）。

規則：
* 人類對戰（HumanVersusMatch）：雙方各一個 HumanSimulator 逐幀
  操作、同 seed 同方塊順序、Zenith 攻擊經濟（B2B charging /
  Surge / combo 倍率 / opener / windup）互送垃圾，先 top out 者輸；
  逾時以消行數、再以攻擊量判定。任一邊是 9 維模型時自動走這條。
* 落點制對戰（VersusMatch，舊版）：80 維模型 / heuristic 互打。
* 晉升條件：挑戰者對現任冠軍 N 局勝率 >= 55%（預設 N=20）。
  晉升後舊冠軍留在池子（最多 5 個）；ELO 初始 1500、K=32，
  只更新實際對戰的雙方。池子空時以啟發式教師 bootstrap。
* 未晉升不丟棄訓練權重：冠軍不變，下一輪從挑戰者繼續訓。
* 只有離線模擬器對戰，絕不對真人、絕不連線。
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from envs.engine.rules import load_ruleset
from envs.engine.simulator import GameConfig, TetrisSimulator
from envs.gym.obs_encoder import ObservationEncoder
from envs.gym.placement import action_mask, build_action_map

POOL_MAX = 5
ELO_K = 32
DEFAULT_ELO = 1500.0


@dataclass
class PoolEntry:
    name: str
    path: str
    elo: float = DEFAULT_ELO
    wins: int = 0
    losses: int = 0
    draws: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.wins + self.losses)


@dataclass
class MatchResult:
    winner: str | None  # "challenger" / "champion" / None（和局）
    challenger_lines: int
    champion_lines: int
    challenger_pieces: int
    champion_pieces: int
    challenger_attack: int = 0
    champion_attack: int = 0
    frames: int = 0


def elo_expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def elo_update(rating: float, opponent_rating: float, score: float, *, k: float = ELO_K) -> float:
    return rating + k * (score - elo_expected(rating, opponent_rating))


def load_agent(spec: str):
    """載入對戰 agent：heuristic / IL .pt / PPO .zip。"""

    if spec == "heuristic":
        from agents.heuristic_agent import HeuristicAgent

        return HeuristicAgent(depth=1)
    if spec.endswith(".pt"):
        from agents.policy_agent import PolicyAgent

        return PolicyAgent(spec)
    if spec.endswith(".zip"):
        from agents.policy_agent import PPOAgent

        return PPOAgent(spec)
    raise ValueError(f"未知的 agent：{spec}（可用 heuristic / xxx.pt / xxx.zip）")


class VersusMatch:
    """一局雙人對戰：兩個 TetrisSimulator 輪流落子、互送垃圾行。"""

    def __init__(self, *, seed: int = 0, max_pieces: int = 500, piece_time: float = 0.5) -> None:
        self.seed = seed
        self.max_pieces = int(max_pieces)
        self.piece_time = float(piece_time)
        self.encoder = ObservationEncoder()

    def _side_state(self, sim: TetrisSimulator) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        snapshot = sim.snapshot()
        placements = sim.legal_placements()
        action_map = build_action_map(placements)
        mask = action_mask(action_map)
        observation = self.encoder.encode(snapshot, mask)
        return observation, {"snapshot": snapshot, "placements": action_map}

    def play(self, challenger: Any, champion: Any, *, seed: int | None = None) -> MatchResult:
        seed = self.seed if seed is None else int(seed)
        rules = load_ruleset()
        # 雙方用同一個 seed：方塊順序相同才公平；垃圾行的洞雖然也來自
        # 同一個 rng 流，但雙方收到垃圾的時機不同，實際落下的洞位置
        # 自然會分岔，不會完全同步。
        sims = [
            TetrisSimulator(GameConfig(rules=rules, mode="versus", seed=seed), seed=seed),
            TetrisSimulator(GameConfig(rules=rules, mode="versus", seed=seed), seed=seed),
        ]
        agents = [challenger, champion]
        while True:
            for side in (0, 1):
                sim = sims[side]
                if sim.top_out:
                    winner = "champion" if side == 0 else "challenger"
                    return self._result(winner, sims)
                if sim.pieces_placed >= self.max_pieces:
                    return self._result(self._decide_by_lines(sims), sims)
                observation, info = self._side_state(sim)
                action = int(agents[side].act(observation, info))
                placements = info["placements"]
                placement = placements.get(action)
                if placement is None:
                    placement = placements[min(placements)] if placements else None
                if placement is None:
                    return self._result("champion" if side == 0 else "challenger", sims)
                result = sim.step_placement(placement, time_cost=self.piece_time)
                events = result.events
                if events.attack_sent > 0:
                    sims[1 - side].receive_garbage(events.attack_sent)
                if sim.top_out:
                    winner = "champion" if side == 0 else "challenger"
                    return self._result(winner, sims)
            if sims[0].pieces_placed >= self.max_pieces or sims[1].pieces_placed >= self.max_pieces:
                return self._result(self._decide_by_lines(sims), sims)

    @staticmethod
    def _decide_by_lines(sims: list[TetrisSimulator]) -> str | None:
        if sims[0].lines_total > sims[1].lines_total:
            return "challenger"
        if sims[1].lines_total > sims[0].lines_total:
            return "champion"
        return None

    @staticmethod
    def _result(winner: str | None, sims: list[TetrisSimulator]) -> MatchResult:
        return MatchResult(
            winner=winner,
            challenger_lines=sims[0].lines_total,
            champion_lines=sims[1].lines_total,
            challenger_pieces=sims[0].pieces_placed,
            champion_pieces=sims[1].pieces_placed,
        )


def spec_action_dim(spec: str) -> int | None:
    """模型 spec 的動作維度（9=人類低階、80=落點制）；非模型回傳 None。"""

    if spec.endswith(".zip"):
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(spec, device="cpu")
        return int(model.action_space.n)  # type: ignore[attr-defined]
    if spec.endswith(".pt"):
        import torch

        payload = torch.load(spec, map_location="cpu", weights_only=False)
        config = {}
        if isinstance(payload, dict):
            config = payload.get("extra", {}).get("config", {}) or {}
            if config.get("n_actions"):
                return int(config["n_actions"])
            state = payload.get("model", payload)
        else:
            state = payload
        for key, value in getattr(state, "items", lambda: [])():
            if key.endswith("head.policy.weight") or key.endswith("policy_head.weight"):
                return int(value.shape[0])
        return None
    return None


class HumanVersusMatch:
    """人類低階（Discrete 9）雙人對戰：逐幀操作、互送垃圾、先頂出者輸。

    與 TetrisHumanEnv 的 versus 模式共用同一套結算：雙方同 seed
    （同方塊順序）、Zenith 攻擊經濟（B2B charging / Surge / combo
    倍率 / opener / windup，``replay_garbage`` 路徑）、攻擊先進
    對手 pending 待取消、沒消行時 tank 落下。每幀交替先後手，
    避免固定先手在同 seed 下滾雪球。逾時（max_frames / max_pieces）
    以消行數、再以攻擊量判定。
    """

    def __init__(
        self,
        challenger_spec: str,
        champion_spec: str,
        *,
        seed: int = 0,
        max_pieces: int = 500,
        max_frames: int = 60 * 180,
    ) -> None:
        from envs.gym.human_env import make_human_controller

        self.specs = [challenger_spec, champion_spec]
        # 挑戰賽是單場評估，模型推論可用 GPU（auto）；訓練 env 裡的
        # 對手才固定 CPU，避免多 process 搶 VRAM。
        self.controllers = [
            make_human_controller(challenger_spec, seed=seed, device="auto"),
            make_human_controller(champion_spec, seed=seed + 1, device="auto"),
        ]
        self.seed = seed
        self.max_pieces = int(max_pieces)
        self.max_frames = int(max_frames)
        self.encoder = ObservationEncoder()

    def play(self, seed: int | None = None) -> MatchResult:
        from envs.engine.human_sim import HumanConfig, HumanSimulator

        seed = self.seed if seed is None else int(seed)
        rules = load_ruleset()
        sims = [
            HumanSimulator(
                HumanConfig(rules=rules, mode="versus", seed=seed, replay_garbage=True),
                seed=seed,
            )
            for _ in range(2)
        ]
        for controller in self.controllers:
            controller.reset()
        frames = 0
        while frames < self.max_frames:
            if sims[0].top_out or sims[1].top_out:
                break
            if max(s.pieces_placed for s in sims) >= self.max_pieces:
                break
            order = (0, 1) if frames % 2 == 0 else (1, 0)
            for side in order:
                sim, other = sims[side], sims[1 - side]
                if sim.top_out or other.top_out:
                    break
                action = self.controllers[side].act(sim, self.encoder)
                events = sim.step_frame(action)
                if events is not None and events.attack_sent > 0 and not other.top_out:
                    other.receive_garbage_ige(int(events.attack_sent))
            frames += 1
        if sims[0].top_out and not sims[1].top_out:
            winner: str | None = "champion"
        elif sims[1].top_out and not sims[0].top_out:
            winner = "challenger"
        elif sims[0].lines_total != sims[1].lines_total:
            winner = "challenger" if sims[0].lines_total > sims[1].lines_total else "champion"
        elif sims[0].attack_sent != sims[1].attack_sent:
            winner = "challenger" if sims[0].attack_sent > sims[1].attack_sent else "champion"
        else:
            winner = None
        return MatchResult(
            winner=winner,
            challenger_lines=sims[0].lines_total,
            champion_lines=sims[1].lines_total,
            challenger_pieces=sims[0].pieces_placed,
            champion_pieces=sims[1].pieces_placed,
            challenger_attack=sims[0].attack_sent,
            champion_attack=sims[1].attack_sent,
            frames=frames,
        )


@dataclass
class League:
    """冠軍池 + 晉升紀錄（checkpoints/selfplay/pool.json）。"""

    pool_dir: Path = Path("checkpoints/selfplay")
    entries: list[PoolEntry] = field(default_factory=list)

    @classmethod
    def load(cls, pool_dir: str | Path) -> "League":
        pool_dir = Path(pool_dir)
        league = cls(pool_dir=pool_dir)
        registry = pool_dir / "pool.json"
        if registry.exists():
            data = json.loads(registry.read_text(encoding="utf-8"))
            league.entries = [PoolEntry(**item) for item in data.get("entries", [])]
        return league

    def save(self) -> None:
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        payload = {"entries": [asdict(entry) for entry in self.entries]}
        (self.pool_dir / "pool.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def champion(self) -> PoolEntry | None:
        return self.entries[0] if self.entries else None

    def add_champion(self, entry: PoolEntry) -> None:
        """新冠軍放第一位；池子超過上限時，ELO 最低的舊成員出局。"""

        rest = sorted((e for e in self.entries if e.name != entry.name), key=lambda e: -e.elo)
        self.entries = [entry, *rest][:POOL_MAX]
        self.save()

    def pick_opponent(self, *, rng: random.Random) -> PoolEntry | None:
        return rng.choice(self.entries) if self.entries else None

    def find(self, spec: str) -> PoolEntry | None:
        for entry in self.entries:
            if entry.path == spec or entry.name == Path(spec).stem:
                return entry
        return None

    def pool_specs(self) -> list[str]:
        """訓練對手池 spec 清單；池子空時以啟發式教師 bootstrap。"""

        return [entry.path for entry in self.entries] or ["heuristic"]

    def bootstrap_heuristic(self) -> PoolEntry:
        """池子空時把啟發式教師放進來當初始冠軍（之後晉升者取代它，
        它留在池子裡當陪練，保持對手多樣性）。"""

        existing = self.find("heuristic")
        if existing is not None:
            return existing
        entry = PoolEntry(name="heuristic", path="heuristic", elo=DEFAULT_ELO)
        if not self.entries:
            self.entries = [entry]
            self.save()
        return self.champion or entry


def run_league(
    challenger_spec: str,
    *,
    champion_spec: str | None = None,
    opponent: str = "champion",
    games: int = 20,
    promote_win_rate: float = 0.55,
    pool_dir: str = "checkpoints/selfplay",
    seed: int = 0,
    max_pieces: int = 500,
    max_frames: int = 60 * 180,
    human: bool | None = None,
) -> dict[str, Any]:
    """打 N 局挑戰賽，勝率達標就晉升，回傳摘要。

    human=None 時自動判斷：任一邊是 9 維人類模型（.zip/.pt）就打
    逐幀人類對戰（HumanVersusMatch）；雙方都是 heuristic 或 80 維
    落點模型時維持舊版 VersusMatch。池子空時先以啟發式教師
    bootstrap 成初始冠軍。
    """

    league = League.load(pool_dir)
    if not league.entries and champion_spec is None:
        league.bootstrap_heuristic()
    rng = random.Random(seed)

    champion_entry: PoolEntry | None = None
    if opponent == "pool":
        champion_entry = league.pick_opponent(rng=rng)
        champion_spec = champion_entry.path if champion_entry else "heuristic"
        print(f"[selfplay] 對手：池子隨機 {champion_entry.name if champion_entry else 'heuristic（池子是空的）'}")
    elif champion_spec is None and league.champion is not None:
        champion_entry = league.champion
        champion_spec = champion_entry.path
        print(f"[selfplay] 對手：現任冠軍 {champion_entry.name}（ELO {champion_entry.elo:.0f}）")
    champion_spec = champion_spec or "heuristic"
    if champion_entry is None:
        champion_entry = league.find(champion_spec)

    if human is None:
        dims = [spec_action_dim(challenger_spec), spec_action_dim(champion_spec)]
        human = 9 in dims or challenger_spec in ("random", "hard_drop", "noop") or champion_spec in ("random", "hard_drop", "noop")

    if human:
        human_match = HumanVersusMatch(
            challenger_spec, champion_spec, seed=seed,
            max_pieces=max_pieces, max_frames=max_frames,
        )
        play = lambda game: human_match.play(seed=seed + game)  # noqa: E731
    else:
        challenger = load_agent(challenger_spec)
        champion = load_agent(champion_spec)
        placement_match = VersusMatch(seed=seed, max_pieces=max_pieces)
        play = lambda game: placement_match.play(challenger, champion, seed=seed + game)  # noqa: E731

    wins = losses = draws = 0
    totals = {"challenger_lines": 0, "champion_lines": 0,
              "challenger_attack": 0, "champion_attack": 0, "frames": 0}
    for game in range(games):
        result = play(game)
        if result.winner == "challenger":
            wins += 1
        elif result.winner == "champion":
            losses += 1
        else:
            draws += 1
        for key in totals:
            totals[key] += int(getattr(result, key, 0))
        print(
            f"[selfplay] 第 {game + 1}/{games} 局：{result.winner or '和局'} "
            f"（挑戰者 {result.challenger_lines} 行 / 冠軍 {result.champion_lines} 行）",
            flush=True,
        )
    decided = wins + losses
    win_rate = wins / max(1, decided)
    promoted = win_rate >= promote_win_rate and decided > 0

    # ELO：挑戰者若已在池子裡沿用其分數，否則 1500 起算；對手只更新
    # 實際對戰的那個池子成員（--opponent pool 時不是冠軍本人）。
    challenger_entry = league.find(challenger_spec)
    challenger_elo = challenger_entry.elo if challenger_entry else DEFAULT_ELO
    champion_elo = champion_entry.elo if champion_entry else DEFAULT_ELO
    score = (wins + 0.5 * draws) / max(1, games)
    new_challenger_elo = elo_update(challenger_elo, champion_elo, score)
    if champion_entry is not None:
        champion_entry.elo = elo_update(champion_elo, challenger_elo, 1.0 - score)
        champion_entry.wins += losses
        champion_entry.losses += wins
        champion_entry.draws += draws
    challenger_elo = new_challenger_elo

    minutes = max(totals["frames"], 1) / 3600.0  # 60fps
    summary: dict[str, Any] = {
        "challenger": challenger_spec,
        "champion": champion_spec,
        "human": bool(human),
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(win_rate, 3),
        "promote_threshold": promote_win_rate,
        "promoted": promoted,
        "challenger_elo": round(challenger_elo, 1),
        "champion_elo": round(champion_entry.elo, 1) if champion_entry else round(champion_elo, 1),
        "mean_challenger_lines": round(totals["challenger_lines"] / max(1, games), 2),
        "mean_champion_lines": round(totals["champion_lines"] / max(1, games), 2),
        "challenger_apm": round(totals["challenger_attack"] / minutes, 2) if totals["frames"] else None,
        "champion_apm": round(totals["champion_attack"] / minutes, 2) if totals["frames"] else None,
    }
    if promoted:
        name = Path(challenger_spec).stem
        league.add_champion(PoolEntry(name=name, path=challenger_spec, elo=challenger_elo, wins=wins, losses=losses, draws=draws))
        print(f"[selfplay] 晉升！{name} 成為新冠軍（ELO {challenger_elo:.0f}），舊冠軍留在池子裡。")
    else:
        league.save()
        print(f"[selfplay] 未晉升（勝率 {win_rate:.0%} < {promote_win_rate:.0%}），冠軍不變（訓練權重不丟棄，下一輪繼續訓）。")
    summary["pool"] = [asdict(entry) for entry in league.entries]
    return summary

def main() -> None:
    parser = argparse.ArgumentParser(description="PPO 自我對戰聯賽（離線模擬器）")
    parser.add_argument("--challenger", required=True, help="挑戰者：heuristic / xxx.pt / xxx.zip")
    parser.add_argument("--champion", default=None, help="冠軍：heuristic / xxx.pt / xxx.zip（預設用池子裡的現任冠軍）")
    parser.add_argument("--opponent", choices=["champion", "pool"], default="champion", help="對手來源")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--promote-win-rate", type=float, default=0.55, help="晉升勝率門檻")
    parser.add_argument("--pool-dir", default="checkpoints/selfplay")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument("--max-frames", type=int, default=60 * 180, help="人類對戰每局幀數上限")
    parser.add_argument("--human", action="store_true", help="強制逐幀人類對戰（Discrete 9）")
    parser.add_argument("--placement", action="store_true", help="強制舊版落點制對戰（80 維）")
    args = parser.parse_args()
    summary = run_league(
        args.challenger,
        champion_spec=args.champion,
        opponent=args.opponent,
        games=args.games,
        promote_win_rate=args.promote_win_rate,
        pool_dir=args.pool_dir,
        seed=args.seed,
        max_pieces=args.max_pieces,
        max_frames=args.max_frames,
        human=True if args.human else False if args.placement else None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
