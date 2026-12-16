"""Phase 6 前的評估：跑基準局並輸出 JSON / Markdown 報告。"""

from __future__ import annotations

import argparse
import json

import gymnasium as gym

import envs  # noqa: F401 - 匯入即完成環境註冊
from agents.heuristic_agent import HeuristicAgent
from agents.policy_agent import PolicyAgent, PPOAgent
from agents.random_agent import RandomAgent
from agents.scripted_agent import ScriptedPlayer
from controllers.difficulty import DifficultyController
from controllers.timing import FakeClock
from evaluators.benchmark import BenchmarkRunner
from evaluators.difficulty_eval import run_difficulty_suite, summarize_fidelity
from evaluators.metrics import aggregate_metrics
from evaluators.report import write_report


def build_agent(kind: str, *, depth: int, model_path: str | None, seed: int):
    """建立要評估的 agent。

    ``--agent policy`` 會依副檔名自動選擇載入器：

    * ``.pt``  → IL 的 ``TetrisNetwork``（PolicyAgent）
    * ``.zip`` → stable-baselines3 的 PPO 模型（PPOAgent）
    """

    if kind == "random":
        return RandomAgent(seed=seed)
    if kind == "scripted":
        return ScriptedPlayer(seed=seed)
    if kind in ("policy", "ppo"):
        if not model_path:
            raise SystemExit("--agent policy 需要指定 --model <checkpoint 路徑>")
        if str(model_path).lower().endswith(".zip"):
            return PPOAgent(model_path, seed=seed)
        return PolicyAgent(model_path, seed=seed)
    return HeuristicAgent(depth=depth, seed=seed)


def _make_env(args) -> gym.Env:
    kwargs = {}
    if args.apm is not None:
        kwargs["opponent_apm"] = float(args.apm)
    if args.piece_time is not None:
        kwargs["piece_time"] = float(args.piece_time)
    if getattr(args, "prefill", None):
        kwargs["prefill"] = args.prefill
        kwargs["prefill_prob"] = float(args.prefill_prob)
    return gym.make(args.env_id, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tetris AI 評估")
    parser.add_argument("--agent", default="heuristic", choices=["heuristic", "random", "policy", "ppo", "scripted"])
    parser.add_argument("--model", default=None, help="policy 的 .pt（IL）或 .zip（PPO）路徑")
    parser.add_argument("--env-id", default="TetrisSurvival-v0")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--tier", default=None, help="若指定則套用 DifficultyController")
    parser.add_argument("--difficulty-suite", action="store_true", help="跑全部七級並檢查保真度")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--out-json", default="logs/report.json")
    parser.add_argument("--out-md", default="logs/report.md")
    parser.add_argument("--apm", type=float, default=None, help="覆寫對手 APM（垃圾行壓力）")
    parser.add_argument("--piece-time", type=float, default=None, help="覆寫每顆方塊耗時（秒），越小 PPS 越高")
    parser.add_argument("--prefill", default=None, help="課程預填盤面（例如 well）")
    parser.add_argument("--prefill-prob", type=float, default=1.0, help="每次 reset 預填的機率")
    args = parser.parse_args()

    if args.difficulty_suite:
        suite = run_difficulty_suite(
            lambda: _make_env(args),
            episodes=1,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        payload = {"suite": suite, "fidelity": summarize_fidelity(suite)}
        write_report(payload["fidelity"], json_path=args.out_json, markdown_path=args.out_md, title="難度保真度報告")
        print(json.dumps(payload["fidelity"], indent=2, ensure_ascii=False))
        return

    agent = build_agent(args.agent, depth=args.depth, model_path=args.model, seed=args.seed)
    controller = None
    if args.tier:
        controller = DifficultyController(args.tier, clock=FakeClock(), seed=args.seed)
    runner = BenchmarkRunner(
        lambda: _make_env(args),
        agent,
        controller=controller,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    episodes = runner.run(episodes=args.episodes)
    summary = aggregate_metrics(episodes)
    write_report(episodes, json_path=args.out_json, markdown_path=args.out_md)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
