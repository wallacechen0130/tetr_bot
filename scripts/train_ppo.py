"""Phase 5：PPO 微調（SB3 + sb3-contrib MaskablePPO）。

一般模式：固定環境訓滿 timesteps（舊行為）。
Self-play 模式（--selfplay，或 config 的 selfplay.enabled=true）：
    訓練拆成 chunk（預設每 chunk 100k 步）→ 每 chunk 結束存
    challenger 快照 → 對現任冠軍打 N 局挑戰賽（scripts/selfplay.py）
    → 勝率 >= 55% 晉升為新冠軍、舊冠軍留在池子 → 下一 chunk 的
    訓練對手每局從池子隨機抽（池子空時以啟發式教師 bootstrap）。
    未晉升不丟棄權重：冠軍不變，下一 chunk 從挑戰者繼續訓。
    每 chunk 的勝率 / ELO / 消行 / APM 寫進
    checkpoints/selfplay/selfplay_log.jsonl。

硬體：本機 RTX 5050 筆電（8GB VRAM、Windows CUDA）為目標。
device=auto 時 SB3 自動用 CUDA（無 CUDA 退回 CPU 並警告）；
對手推論固定 CPU，省 VRAM 給學習者。見 docs/15_selfplay.md。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from envs.config import load_yaml
from trainers.common import write_json

try:
    from trainers.ppo_trainer import PPOTrainer
except ModuleNotFoundError as exc:  # pragma: no cover - 缺依賴時給出可執行的指示
    raise SystemExit(
        f"PPO 需要 stable-baselines3 與 sb3-contrib（{exc.name} 找不到）。\n"
        "請先安裝依賴：pip install -r requirements-colab.txt（或 pip install -r requirements.txt）"
    ) from exc


def _report_device(requested: str) -> str:
    try:
        import torch

        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else "無 CUDA"
    except Exception:  # pragma: no cover
        cuda, name = False, "torch 不可用"
    print(f"[train_ppo] device={requested}（CUDA 可用：{cuda}，{name}）")
    if requested in ("auto", "cuda") and not cuda:
        print("[train_ppo] ⚠️ 沒有 CUDA，退回 CPU 訓練（慢很多）；"
              "RTX 50 系列請裝 CUDA 12.8+ 版 torch："
              "pip install torch --index-url https://download.pytorch.org/whl/cu128")
    return requested


def _append_log(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_selfplay(
    trainer: PPOTrainer,
    config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Self-play 訓練迴圈：chunk 訓練 → 挑戰賽 → 晉升/保留 → 下一 chunk。"""

    from scripts.selfplay import League, run_league

    sp_cfg = config.get("selfplay", {}) or {}
    pool_dir = Path(args.selfplay_pool_dir or sp_cfg.get("pool_dir", "checkpoints/selfplay"))
    chunk_steps = int(args.selfplay_chunk_timesteps or sp_cfg.get("chunk_timesteps", 100_000))
    eval_games = int(args.selfplay_eval_games or sp_cfg.get("eval_games", 20))
    promote_rate = float(
        args.selfplay_promote_win_rate
        if args.selfplay_promote_win_rate is not None
        else sp_cfg.get("promote_win_rate", 0.55)
    )
    eval_max_pieces = int(sp_cfg.get("eval_max_pieces", 500))
    eval_max_frames = int(sp_cfg.get("eval_max_frames", 60 * 180))
    total_steps = int(
        args.timesteps or config.get("train", {}).get("total_timesteps", 1_000_000)
    )
    il_weights = None if args.no_warm_start else args.il_weights

    # 分段式獎勵課程：第一階段用 scaffold（時間壓力＋放置獎勵＋重罰死亡），
    # 挑戰賽平均消行達標後自動切回原版手感獎勵。
    cur_cfg = config.get("curriculum", {}) or {}
    scaffold_reward = cur_cfg.get("scaffold_reward")
    target_reward = str(cur_cfg.get("target_reward", "configs/reward_original.yaml"))
    switch_min_lines = float(cur_cfg.get("switch_min_lines", 1.0))
    reward_phase = "original"
    if bool(cur_cfg.get("enabled", False)) and scaffold_reward:
        trainer.env_kwargs["reward_config"] = load_yaml(str(scaffold_reward))
        reward_phase = "scaffold"
        print(
            f"[curriculum] 第一階段 scaffold 獎勵：{scaffold_reward}"
            f"（挑戰賽平均消行 >= {switch_min_lines} 後切回 {target_reward}）",
            flush=True,
        )

    league = League.load(pool_dir)
    if not league.entries:
        league.bootstrap_heuristic()
        print("[selfplay] 池子是空的：以啟發式教師 bootstrap 為初始冠軍/陪練對手。")

    # 人類 versus 環境：對手池在每個 chunk 開始時刷新（晉升後新成員入池）。
    trainer.env_id = str(sp_cfg.get("env_id", "TetrisHumanVersus-v0"))
    trainer.env_kwargs = {
        **trainer.env_kwargs,
        "mode": "versus",
        "opponent_apm": 0.0,
    }

    resume_from: str | None = args.resume
    trained = 0
    iteration = 0
    history: list[dict[str, Any]] = []
    log_path = pool_dir / "selfplay_log.jsonl"
    while trained < total_steps:
        iteration += 1
        steps = min(chunk_steps, total_steps - trained)
        pool_specs = League.load(pool_dir).pool_specs()
        trainer.env_kwargs["opponent_pool"] = pool_specs
        print(
            f"[selfplay] chunk {iteration}：訓 {steps} 步（累計 {trained}/{total_steps}），"
            f"對手池={pool_specs}，resume={resume_from or 'IL warm start / 全新'}",
            flush=True,
        )
        result = trainer.run(
            total_timesteps=steps,
            resume_from=resume_from,
            il_weights=il_weights if iteration == 1 and not resume_from else None,
            use_wandb=args.wandb,
        )
        trained += steps
        # challenger 快照：final.zip 會被下一 chunk 覆寫，晉升入池的
        # 必須是不可變的獨立檔案，否則池子裡的「舊冠軍」會跟著變強。
        challenger_path = pool_dir / f"challenger-iter{iteration}.zip"
        pool_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result["model_path"], challenger_path)
        resume_from = str(challenger_path)

        summary = run_league(
            str(challenger_path),
            opponent="champion",
            games=eval_games,
            promote_win_rate=promote_rate,
            pool_dir=str(pool_dir),
            seed=int(config.get("train", {}).get("seed", 0)) + iteration * 1000,
            max_pieces=eval_max_pieces,
            max_frames=eval_max_frames,
            human=True,
        )
        chunk_phase = reward_phase
        if reward_phase == "scaffold" and summary["mean_challenger_lines"] >= switch_min_lines:
            trainer.env_kwargs["reward_config"] = load_yaml(target_reward)
            reward_phase = "original"
            print(
                f"[curriculum] 挑戰賽平均消行 {summary['mean_challenger_lines']:.2f} "
                f">= {switch_min_lines} → 從下一輪起切回原版獎勵（{target_reward}）",
                flush=True,
            )
        record = {
            "iteration": iteration,
            "trained_timesteps": trained,
            "challenger": str(challenger_path),
            "reward_phase": chunk_phase,
            "opponent_pool": pool_specs,
            **{k: summary[k] for k in (
                "champion", "wins", "losses", "draws", "win_rate", "promoted",
                "challenger_elo", "champion_elo", "mean_challenger_lines",
                "mean_champion_lines", "challenger_apm", "champion_apm",
            )},
            "pool": summary["pool"],
        }
        history.append(record)
        _append_log(log_path, record)
        print(
            f"[selfplay] chunk {iteration} 結果：勝率 {summary['win_rate']:.0%} "
            f"（{summary['wins']}W/{summary['losses']}L/{summary['draws']}D）"
            f"晉升={summary['promoted']} ELO={summary['challenger_elo']:.0f} "
            f"APM={summary['challenger_apm']}",
            flush=True,
        )

    return {
        "mode": "selfplay",
        "total_timesteps": trained,
        "iterations": iteration,
        "final_model": resume_from,
        "pool_dir": str(pool_dir),
        "log": str(log_path),
        "history": history,
        "pool": [entry.__dict__ for entry in League.load(pool_dir).entries],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO 微調（可選 self-play 聯盟）")
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--vec", default=None, choices=["subproc", "dummy"])
    parser.add_argument("--resume", default=None, help="由 checkpoint 續訓（.zip）")
    parser.add_argument("--il-weights", default=None, help="IL 熱啟動權重（.pt，heuristic/replay IL）")
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--out", default="logs/ppo_result.json")
    parser.add_argument("--device", default=None, help="auto / cuda / cpu（預設 config 或 auto）")
    parser.add_argument("--n-steps", type=int, default=None, help="覆寫 PPO rollout 長度（smoke 用）")
    parser.add_argument("--batch-size", type=int, default=None, help="覆寫 PPO batch（OOM 時調小）")
    parser.add_argument("--selfplay", action="store_true", help="啟用 self-play 聯盟訓練")
    parser.add_argument("--no-selfplay", action="store_true", help="停用 config 裡的 selfplay")
    parser.add_argument("--selfplay-pool-dir", default=None)
    parser.add_argument("--selfplay-chunk-timesteps", type=int, default=None)
    parser.add_argument("--selfplay-eval-games", type=int, default=None)
    parser.add_argument("--selfplay-promote-win-rate", type=float, default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    trainer = PPOTrainer(config)
    if args.n_envs:
        trainer.n_envs = int(args.n_envs)
    if args.vec:
        trainer.vec_type = args.vec
    if args.n_steps:
        trainer.hyperparams["n_steps"] = int(args.n_steps)
    if args.batch_size:
        trainer.hyperparams["batch_size"] = int(args.batch_size)
    # config 的 model.lr 與 trainer 讀的 learning_rate 對齊。
    model_cfg = config.get("model", {}) or {}
    if model_cfg.get("lr") is not None and model_cfg.get("learning_rate") is None:
        trainer.hyperparams["learning_rate"] = float(model_cfg["lr"])
    device = _report_device(str(args.device or model_cfg.get("device", "auto")))
    trainer.hyperparams["device"] = device
    if args.no_warm_start:
        # 注意：只把 il_weights 設成 None 沒用，run() 會回頭吃 config 的 il_warm_start
        config.setdefault("train", {})["il_warm_start"] = None

    selfplay_enabled = (args.selfplay or bool((config.get("selfplay", {}) or {}).get("enabled"))) and not args.no_selfplay
    if selfplay_enabled:
        result = run_selfplay(trainer, config, args)
    else:
        il_weights = None if args.no_warm_start else args.il_weights
        result = trainer.run(
            total_timesteps=args.timesteps,
            resume_from=args.resume,
            il_weights=il_weights,
            use_wandb=args.wandb,
        )
        result["eval"] = trainer.evaluate(episodes=3)
    write_json(args.out, result)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
