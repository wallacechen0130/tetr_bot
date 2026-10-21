"""DAgger：用模型實際走到的盤面，重新向教師要最佳落點。

為什麼需要：單純的模仿學習（只學教師走過的盤面）會遇到
**誤差累積（compounding error）** —— 模型一旦走錯一步，
它看到的盤面就離開教師的資料分佈，之後只會越錯越多。

DAgger（Dataset Aggregation）的做法：

1. 讓模型自己玩（會走到它自己的錯誤盤面）
2. 在**模型走到的每個盤面**上，問教師「這裡最佳落點是什麼」
3. 把這些新標籤加進資料集，重新訓練

流程中保留 ``beta`` 機率聽教師的動作（避免模型一路歪掉），
其餘時候聽模型的動作（這樣才能蒐集到模型會犯錯的狀態）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

import envs  # noqa: F401 - 匯入即完成環境註冊
from agents.heuristic_agent import HeuristicAgent
from datasets.manifest import load_manifest, write_manifest
from datasets.writer import DatasetWriter, build_sample
from envs.config import resolve_path
from envs.progress import progress_bar


def build_agent(model_path: str) -> Any:
    """依副檔名建立 agent：``.pt`` → IL、``.zip`` → PPO。"""

    if str(model_path).lower().endswith(".zip"):
        from agents.policy_agent import PPOAgent

        return PPOAgent(model_path)
    from agents.policy_agent import PolicyAgent

    return PolicyAgent(model_path)


def collect(
    agent: Any,
    *,
    root: str | Path,
    episodes: int = 20,
    beta: float = 0.5,
    max_pieces: int = 240,
    seed: int = 12345,
    depth: int = 1,
    env_id: str = "TetrisSurvival-v0",
    shard_size: int = 5000,
    show_progress: bool | None = None,
) -> dict[str, Any]:
    """收集 DAgger 樣本並合併進既有資料集（沒有 manifest 就建立新的）。"""

    root = resolve_path(root)
    root.mkdir(parents=True, exist_ok=True)
    teacher = HeuristicAgent(depth=depth, seed=seed)
    env = gym.make(env_id, seed=seed)
    env.unwrapped.set_piece_time(0.5)
    rng = np.random.default_rng(seed)

    writer = DatasetWriter(
        root,
        name=root.name,
        formats=("npz",),
        shard_size=shard_size,
        shard_prefix="dagger",
        write_manifest_file=False,  # 由下面合併既有 manifest
        config={"dagger_beta": beta, "dagger_depth": depth, "model": type(agent).__name__},
        generator="dagger",
    )

    added = 0
    teacher_steps = 0
    with progress_bar(total=episodes, desc="DAgger 收集", unit="episode", enable=show_progress) as bar:
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + episode)
            for step in range(max_pieces):
                candidates = teacher.rank(info["snapshot"], info["placements"])
                if not candidates:
                    break
                best = candidates[0]
                writer.add(
                    build_sample(
                        observation,
                        action=best.action,
                        candidates=candidates,
                        context=[episode, step, int(info["lines_total"]), int(info["snapshot"].combo)],
                    )
                )
                added += 1
                use_teacher = bool(rng.random() < beta)
                teacher_steps += int(use_teacher)
                action = best.action if use_teacher else agent.act(observation, info)
                observation, _reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            bar.update(1)
            bar.set_postfix(samples=added, teacher_ratio=f"{teacher_steps / max(1, added):.2f}")
    env.close()
    new_manifest = writer.close()

    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = load_manifest(root)
        manifest.shards.extend(new_manifest.shards)
        manifest.num_samples += new_manifest.num_samples
        manifest.num_shards = len(manifest.shards)
        manifest.config = {
            **manifest.config,
            "dagger": {"episodes": episodes, "beta": beta, "added": new_manifest.num_samples},
        }
    else:
        manifest = new_manifest
    write_manifest(manifest_path, manifest)

    return {
        "root": str(root),
        "added_samples": added,
        "teacher_ratio": teacher_steps / max(1, added),
        "total_samples": manifest.num_samples,
        "num_shards": manifest.num_shards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DAgger：用模型走過的盤面重新向教師要標籤")
    parser.add_argument("--model", required=True, help="目前模型（.pt 或 .zip）")
    parser.add_argument("--data-root", default="datasets/heuristic-v1", help="要合併進去的資料集")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--beta", type=float, default=0.5, help="聽教師的機率（0.5 = 一半一半）")
    parser.add_argument("--max-pieces", type=int, default=240)
    parser.add_argument("--depth", type=int, default=1, help="教師搜尋深度")
    parser.add_argument("--env-id", default="TetrisSurvival-v0")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    agent = build_agent(args.model)
    summary = collect(
        agent,
        root=args.data_root,
        episodes=args.episodes,
        beta=args.beta,
        max_pieces=args.max_pieces,
        seed=args.seed,
        depth=args.depth,
        env_id=args.env_id,
        shard_size=args.shard_size,
        show_progress=False if args.no_progress else None,
    )
    print("\nDAgger 完成：")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("\n下一步：重新訓練 IL（會包含新加入的樣本）")
    print(f"  python -m scripts.train_il --data-root {summary['root']} --epochs 30")


if __name__ == "__main__":
    main()
