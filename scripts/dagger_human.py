"""9 維人類控制空間的 DAgger：用啟發式教師修 BC 的誤差累積。

流程（每一輪 iteration）：
1. 目前的 IL 模型在 TetrisHumanVersus-v0 跑 N 局，每幀同時問啟發式教師
   該按哪個鍵；以 beta 機率執行教師動作（混合策略，讓局面留在可學的範圍）。
2. 把「模型實際走到的狀態 + 教師標籤」寫成 datasets 格式。
3. 用這批 on-policy 資料微調（warm start 自上一輪的 best.pt）。
4. 評估：確定性策略跑 2 局，記錄 pieces / lines。

達標條件：連續 2 輪 `pieces >= min_pieces` 且 `lines >= min_lines`，
就把模型寫到 checkpoints/il-human/best.pt 並以 exit code 0 結束
（外層再接著開 PPO）。

用法：
    python -m scripts.dagger_human --model checkpoints/il-human/best.pt \
        --iterations 6 --episodes 24 --beta 0.5 --epochs 4
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np

import envs  # noqa: F401
from datasets.writer import DatasetWriter
from envs.gym.human_env import HeuristicKeyController
from envs.gym.obs_encoder import vector_from_observation
from policies.factory import build_network
from trainers.common import ensure_dir, load_checkpoint, resolve_device
from trainers.il_trainer import ILConfig, ILTrainer

N_ACTIONS = 9
VECTOR_DIM = 89
ENV_ID = "TetrisHumanVersus-v0"
ENV_KWARGS = {
    "opponent_pool": ["heuristic"],
    "opponent_apm": 0.0,
    "reward_config": "configs/reward_original.yaml",
}


def load_net(path: str | Path, device):
    torch = __import__("torch")
    net = build_network("resnet", vector_dim=VECTOR_DIM, n_actions=N_ACTIONS)
    if Path(path).is_file():
        load_checkpoint(path, net, map_location=device)
    return net.to(device).eval(), torch


def greedy_action(net, obs, device, torch) -> int:
    with torch.no_grad():
        board = torch.as_tensor(np.asarray(obs["board"])[None], dtype=torch.float32, device=device)
        vector = torch.as_tensor(vector_from_observation(obs)[None], dtype=torch.float32, device=device)
        mask = torch.as_tensor(np.asarray(obs["action_mask"])[None], dtype=torch.float32, device=device)
        logits, _ = net(board, vector, mask)
        return int(torch.argmax(logits, dim=-1).item())


def collect(net, device, torch, *, episodes: int, beta: float, out_dir: Path, seed: int = 0) -> dict:
    ensure_dir(out_dir)
    writer = DatasetWriter(
        out_dir,
        name=out_dir.name,
        formats=("npz",),
        shard_size=5000,
        config={"source": "dagger-human", "beta": beta},
        generator="dagger-human",
    )
    env = gym.make(ENV_ID, **ENV_KWARGS)
    rng = np.random.default_rng(seed + 17)
    samples = 0
    teacher_frames = 0
    episode_stats: list[dict] = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed * 1000 + ep)
        teacher = HeuristicKeyController()
        teacher.reset()
        frames = 0
        while True:
            teacher_action = int(teacher.act(env.unwrapped.sim, None))
            student_action = greedy_action(net, obs, device, torch)
            use_teacher = bool(rng.random() < beta)
            action = teacher_action if use_teacher else student_action
            teacher_frames += int(use_teacher)
            mask = np.asarray(obs["action_mask"]).astype(np.int8)
            writer.add(
                {
                    "board": np.asarray(obs["board"]).astype(np.uint8),
                    "vector": vector_from_observation(obs).astype(np.float16),
                    "mask": mask,
                    "action": np.int16(teacher_action),
                    "topk_actions": np.array([teacher_action, -1, -1, -1, -1], dtype=np.int16),
                    "topk_scores": np.array([1.0, 0, 0, 0, 0], dtype=np.float32),
                    "context": np.array([0, frames, 0, 0], dtype=np.int32),
                }
            )
            samples += 1
            obs, _reward, term, trunc, info = env.step(action)
            frames += 1
            if term or trunc:
                break
        episode_stats.append({"frames": frames, "pieces": info.get("pieces", 0),
                              "lines": info.get("lines_total", 0)})
        print(
            f"  [collect] ep {ep + 1}/{episodes}: frames={frames} pieces={info.get('pieces')} "
            f"lines={info.get('lines_total')}",
            flush=True,
        )
    env.close()
    writer.close()
    return {"samples": samples, "teacher_ratio": teacher_frames / max(1, samples),
            "episodes": episode_stats}


def evaluate(net, device, torch, episodes: int = 2, seed: int = 9000) -> dict:
    env = gym.make(ENV_ID, **ENV_KWARGS)
    pieces, lines = [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        while True:
            obs, _r, term, trunc, info = env.step(greedy_action(net, obs, device, torch))
            if term or trunc:
                break
        pieces.append(int(info.get("pieces", 0)))
        lines.append(int(info.get("lines_total", 0)))
    env.close()
    return {"pieces": float(np.mean(pieces)), "lines": float(np.mean(lines))}


def main() -> None:
    ap = argparse.ArgumentParser(description="9 維人類控制空間 DAgger")
    ap.add_argument("--model", default="checkpoints/il-human/best.pt")
    ap.add_argument("--out-root", default="checkpoints/dagger-human")
    ap.add_argument("--data-root", default="datasets/dagger-human")
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.85, help="第一輪教師參與率（之後每輪 ×0.75，最低 0.2）")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-pieces", type=int, default=40)
    ap.add_argument("--min-lines", type=int, default=5)
    ap.add_argument("--patience-criteria", type=int, default=2)
    args = ap.parse_args()

    device = resolve_device("auto")
    out_root = Path(args.out_root)
    ensure_dir(out_root)
    current = args.model
    hits = 0
    history: list[dict] = []

    net, torch = load_net(current, device)
    for it in range(1, args.iterations + 1):
        print(f"[dagger] === iteration {it} （權重 {current}）===", flush=True)
        beta = max(0.2, args.beta * (0.75 ** (it - 1)))
        print(f"[dagger] 本輪教師參與率 beta={beta:.2f}", flush=True)
        data_dir = Path(f"{args.data_root}-v{it}")
        stats = collect(net, device, torch, episodes=args.episodes, beta=beta,
                        out_dir=data_dir, seed=it)
        print(f"[dagger] 收集 {stats['samples']} 筆樣本，教師參與率 {stats['teacher_ratio']:.2f}", flush=True)

        ckpt_dir = out_root / f"iter{it}"
        trainer = ILTrainer(
            ILConfig(
                data_root=str(data_dir),
                checkpoint_dir=str(ckpt_dir),
                network="resnet",
                n_actions=N_ACTIONS,
                vector_dim=VECTOR_DIM,
                batch_size=256,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=1e-4,
                val_fraction=0.05,
                topk_soft_targets=1,
                topk_weight=0.0,
                num_workers=0,
                device=str(device),
            ),
            device=str(device),
        )
        load_checkpoint(current, trainer.model, map_location=device)
        result = trainer.fit(epochs=args.epochs)
        best = Path(result.get("checkpoint", ckpt_dir / "best.pt"))
        if not best.is_file():
            best = Path(current)
        current = str(best)

        net, torch = load_net(current, device)
        score = evaluate(net, device, torch)
        print(
            f"[dagger] iteration {it} 結果：pieces={score['pieces']:.1f} lines={score['lines']:.1f}",
            flush=True,
        )
        history.append({"iteration": it, "samples": stats["samples"], **score,
                        "teacher_ratio": stats["teacher_ratio"], "checkpoint": current})

        if score["pieces"] >= args.min_pieces and score["lines"] >= args.min_lines:
            hits += 1
        else:
            hits = 0
        if hits >= args.patience_criteria:
            target = Path("checkpoints/il-human/best.pt")
            ensure_dir(target.parent)
            shutil.copyfile(current, target)
            print(f"[dagger] 達標（連續 {hits} 輪 pieces>={args.min_pieces} 且 lines>={args.min_lines}）", flush=True)
            print(f"[dagger] 已複製到 {target}", flush=True)
            break

    ensure_dir(Path("logs"))
    Path("logs/dagger_history.json").write_text(
        json.dumps({"history": history, "final": current}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"final_model": current, "history": history}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
