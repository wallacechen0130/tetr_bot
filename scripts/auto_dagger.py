"""無人監督 DAgger 迴圈：收集→微調 IL→實戰評估→保留最佳，直到截止時間。

為什麼不用純 PPO 續訓：實測連續兩輪 600k 步都停在 ~79.8 行（低於基準 84.6），
已經飽和。DAgger 是這個專案唯一「每輪都真的變強」的方法（39→53→172 行），
而且每輪只需 10–15 分鐘，適合長時間無人監督。

每一輪：
1. 用目前最佳模型跑 N 局，混合策略（β=0.5 聽教師），收集教師修正樣本
2. 用「目前的權重」微調 IL（--init-model），不是從頭訓練（先前退步的主因）
3. 8 局 argmax 實戰評估，只有贏過目前最佳才替換

用法：
    python -m scripts.auto_dagger --start-model checkpoints/ppo-temp3/final.zip `
        --deadline 2026-12-14T18:00 --dir checkpoints/auto-dagger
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


def _run(cmd: list[str], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=fh)


def _evaluate(py: str, model: Path, episodes: int, out: Path, log_path: Path) -> dict:
    _run(
        [py, "-m", "scripts.evaluate", "--agent", "policy", "--model", str(model),
         "--env-id", "TetrisSurvival-v0", "--episodes", str(episodes),
         "--out-json", str(out), "--out-md", str(out.with_suffix(".md"))],
        log_path,
    )
    if not out.is_file():
        return {}
    try:
        return json.loads(out.read_text(encoding="utf-8")).get("summary", {})
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-model", default="checkpoints/ppo-temp3/final.zip")
    ap.add_argument("--deadline", default="2026-12-14T18:00")
    ap.add_argument("--episodes", type=int, default=64, help="每輪 DAgger 收集局數")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--max-pieces", type=int, default=300)
    ap.add_argument("--il-epochs", type=int, default=15)
    ap.add_argument("--il-config", default="configs/il_sharp.yaml")
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--dir", default="checkpoints/auto-dagger")
    ap.add_argument("--min-minutes", type=int, default=20)
    args = ap.parse_args()

    py = sys.executable
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "auto_dagger.log"
    history = root / "history.jsonl"
    deadline = datetime.fromisoformat(args.deadline)

    best = Path(args.start_model)
    summary = _evaluate(py, best, args.eval_episodes, root / "eval_baseline.json", log_path)
    best_lines = float(summary.get("mean_lines", 0.0))
    best_pieces = float(summary.get("mean_pieces", 0.0))
    print(f"[dagger-loop] 基準 {best}: {best_pieces:.1f} 顆 / {best_lines:.1f} 行", flush=True)

    rnd = 0
    while True:
        remaining = (deadline - datetime.now()).total_seconds() / 60
        if remaining < args.min_minutes:
            print(f"[dagger-loop] 剩 {remaining:.0f} 分鐘，停止", flush=True)
            break
        rnd += 1
        data_dir = root / f"data_r{rnd}"
        if data_dir.exists():
            shutil.rmtree(data_dir)
        ckpt_dir = root / f"il_r{rnd}"
        print(f"[dagger-loop] === round {rnd}（剩 {remaining/60:.1f}h，base={best.name}）===", flush=True)
        started = time.time()
        code = _run(
            [py, "-m", "scripts.aggregate_dagger", "--model", str(best),
             "--data-root", str(data_dir), "--episodes", str(args.episodes),
             "--beta", str(args.beta), "--max-pieces", str(args.max_pieces)],
            log_path,
        )
        if code != 0:
            print(f"[dagger-loop] 收集失敗（exit={code}），90 秒後重試", flush=True)
            time.sleep(90)
            continue
        code = _run(
            [py, "-m", "scripts.train_il", "--config", args.il_config,
             "--data-root", str(data_dir), "--epochs", str(args.il_epochs),
             "--init-model", str(best), "--checkpoint-dir", str(ckpt_dir),
             "--out", str(root / f"il_result_r{rnd}.json")],
            log_path,
        )
        candidate = ckpt_dir / "best.pt"
        record = {"round": rnd, "started": datetime.now().isoformat(timespec="seconds"),
                  "exit": code, "base": str(best),
                  "minutes": round((time.time() - started) / 60, 1)}
        if code != 0 or not candidate.is_file():
            record["note"] = "IL 失敗"
            history.open("a", encoding="utf-8").write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[dagger-loop] IL 失敗（exit={code}），保留原最佳", flush=True)
            continue
        summary = _evaluate(py, candidate, args.eval_episodes, root / f"eval_r{rnd}.json", log_path)
        lines = float(summary.get("mean_lines", 0.0))
        pieces = float(summary.get("mean_pieces", 0.0))
        better = lines > best_lines
        record.update({"pieces": pieces, "lines": lines, "new_best": better, "model": str(candidate)})
        history.open("a", encoding="utf-8").write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[dagger-loop] round {rnd}: {pieces:.1f} 顆 / {lines:.1f} 行"
              f"（最佳 {best_pieces:.1f} / {best_lines:.1f}）{'  ← 新最佳' if better else ''}", flush=True)
        if better:
            best_lines, best_pieces = lines, pieces
            best = root / "best.pt"
            shutil.copyfile(candidate, best)
            shutil.copyfile(root / f"eval_r{rnd}.json", root / "eval_best.json")

    print(f"[dagger-loop] 結束。最佳模型：{best}（{best_pieces:.1f} 顆 / {best_lines:.1f} 行）", flush=True)


if __name__ == "__main__":
    main()
