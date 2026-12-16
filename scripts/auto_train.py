"""無人監督連續訓練：PPO 續訓 → 實戰評估 → 保留最佳，直到截止時間。

用途：使用者不在（沒有網路監督）時，讓機器自己一直練到指定時間。
每一輪都是「從目前最佳模型續訓 N 步 → 用 8 局 argmax 實戰評估 →
只有真的比較好才換掉最佳模型」，所以就算某一輪訓壞，最佳模型也不會被蓋掉。

用法：
    python -m scripts.auto_train --config configs/ppo_temp3.yaml `
        --start-model checkpoints/ppo-temp3/final.zip `
        --deadline 2026-12-14T18:00 --steps 600000 --dir checkpoints/auto
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.config import load_yaml  # noqa: E402


def _run(cmd: list[str], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=fh)


def _evaluate(py: str, model: Path, episodes: int, out: Path, log_path: Path, apm: float | None = None,
              piece_time: float | None = None) -> dict:
    cmd = [
        py, "-m", "scripts.evaluate",
        "--agent", "policy", "--model", str(model),
        "--env-id", "TetrisSurvival-v0", "--episodes", str(episodes),
        "--out-json", str(out), "--out-md", str(out.with_suffix(".md")),
    ]
    if apm is not None:
        cmd += ["--apm", str(apm)]
    if piece_time is not None:
        cmd += ["--piece-time", str(piece_time)]
    _run(cmd, log_path)
    if not out.is_file():
        return {}
    try:
        return json.loads(out.read_text(encoding="utf-8")).get("summary", {})
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ppo_temp3.yaml")
    ap.add_argument("--start-model", default="checkpoints/ppo-temp3/final.zip")
    ap.add_argument("--deadline", default="2026-12-14T18:00")
    ap.add_argument("--steps", type=int, default=600_000)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--eval-apm", type=float, default=None, help="評估時的對手 APM（要與訓練環境一致）")
    ap.add_argument("--eval-piece-time", type=float, default=None, help="評估時的每顆耗時（秒）")
    ap.add_argument("--seed-jitter", action="store_true", help="每輪把 train.seed 加一個偏移，避免固定 seed 造成同一個定點")
    ap.add_argument("--always-continue", action="store_true", help="不看是否贏過最佳，每輪都從剛訓完的 final 繼續（課程學習用）")
    ap.add_argument("--dir", default="checkpoints/auto")
    ap.add_argument("--min-minutes", type=int, default=35, help="剩餘時間少於這個分鐘數就不再開新的一輪")
    args = ap.parse_args()

    py = sys.executable
    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "auto_train.log"
    history = out_dir / "history.jsonl"
    cfg = load_yaml(args.config)
    ckpt_dir = Path(cfg.get("checkpoint", {}).get("dir", "checkpoints/ppo-temp3"))
    deadline = datetime.fromisoformat(args.deadline)

    best = Path(args.start_model)
    summary = _evaluate(py, best, args.episodes, out_dir / "eval_baseline.json", log_path, args.eval_apm,
                         args.eval_piece_time)
    best_lines = float(summary.get("mean_lines", 0.0))
    best_pieces = float(summary.get("mean_pieces", 0.0))
    print(f"[auto] 基準 {best}: {best_pieces:.1f} 顆 / {best_lines:.1f} 行", flush=True)

    iteration = 0
    while True:
        remaining = (deadline - datetime.now()).total_seconds() / 60
        if remaining < args.min_minutes:
            print(f"[auto] 剩餘 {remaining:.0f} 分鐘，停止開新的一輪", flush=True)
            break
        iteration += 1
        print(f"[auto] === round {iteration}（剩 {remaining/60:.1f} 小時，base={best}）===", flush=True)
        started = time.time()
        cfg_path = args.config
        if args.seed_jitter:
            import yaml as _yaml
            base_cfg = _yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
            base_seed = int(base_cfg.get("train", {}).get("seed", 12345))
            base_cfg.setdefault("train", {})["seed"] = base_seed + iteration * 7919
            cfg_path = str(out_dir / f"config_r{iteration}.yaml")
            Path(cfg_path).write_text(_yaml.safe_dump(base_cfg, allow_unicode=True), encoding="utf-8")
        code = _run(
            [py, "-m", "scripts.train_ppo", "--config", cfg_path,
             "--resume", str(best), "--timesteps", str(args.steps)],
            log_path,
        )
        final = ckpt_dir / "final.zip"
        record = {
            "round": iteration,
            "started": datetime.now().isoformat(timespec="seconds"),
            "exit": code,
            "minutes": round((time.time() - started) / 60, 1),
            "base": str(best),
        }
        if code != 0 or not final.is_file():
            record["note"] = "訓練失敗，保留原最佳模型"
            history.open("a", encoding="utf-8").write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[auto] 訓練失敗（exit={code}），60 秒後重試", flush=True)
            time.sleep(60)
            continue

        summary = _evaluate(py, final, args.episodes, out_dir / f"eval_round{iteration}.json", log_path, args.eval_apm,
                           args.eval_piece_time)
        lines = float(summary.get("mean_lines", 0.0))
        pieces = float(summary.get("mean_pieces", 0.0))
        record.update({"pieces": pieces, "lines": lines, "model": str(final)})
        better = lines > best_lines
        record["new_best"] = better
        history.open("a", encoding="utf-8").write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[auto] round {iteration}: {pieces:.1f} 顆 / {lines:.1f} 行"
              f"（最佳 {best_pieces:.1f} / {best_lines:.1f}）{'  ← 新最佳' if better else ''}", flush=True)
        if better:
            best_lines, best_pieces = lines, pieces
            best = out_dir / "best.zip"
            shutil.copyfile(final, best)
            shutil.copyfile(out_dir / f"eval_round{iteration}.json", out_dir / "eval_best.json")
        if args.always_continue and final.is_file():
            best = final
            print(f"[auto] always-continue：下一輪從 {best.name} 續訓", flush=True)

    print(f"[auto] 結束。最佳模型：{best}（{best_pieces:.1f} 顆 / {best_lines:.1f} 行）", flush=True)


if __name__ == "__main__":
    main()
