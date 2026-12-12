"""把 .ttr / .ttrm 錄影轉成 IL 資料集（datasets/ 格式）。

流程：
1. 讀取錄影（--input 目錄或 --replay 單檔）。支援：
   - `.ttr`：單人（40L / Zenit）錄影，一個檔案一局。
   - `.ttrm`：Tetra League 1v1 多人錄影，一個檔案含多局（parse_ttrm）。
2. 用 replays/ttr.py 逐幀重播每一局，產生 (state, 低階動作) 樣本。
3. **只有最終統計驗證通過的錄影才採納**（pieces/lines 與錄影的
   results.stats 一致）。驗證不通過的錄影不進 IL 資料集，只把
   每顆方塊的按鍵序列寫成 key_sequences.jsonl（不含棋盤狀態，
   不能直接當 IL 樣本，僅供日後參考）。
4. 寫成 datasets/ 格式（npz shards + manifest.json，SAMPLE_KEYS 與
   heuristic 資料集相同，但 action 是 9 維低階動作、mask 是 9 維、
   vector 是 89 維），可直接給 configs/il_human.yaml 訓練。

多核：`--workers N` 用 multiprocessing 平行解析（每個 worker 負責
一個檔案，樣本以 imap_unordered 串流回主行程寫入，不會一次吃光記憶體）。
Windows 上必須用 `python -m scripts.replay_to_dataset` 執行（spawn
需要可 import 的模組路徑），直接跑檔案路徑會失敗。

用法：
    python -m scripts.replay_to_dataset --input replays/league-top100 \
        --out datasets/replay-league-full-v1 --name replay-league-full-v1 --workers 12
    python -m scripts.replay_to_dataset --replay /tmp/test_40l.ttr --out datasets/replay-human-v1
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from datasets.manifest import DatasetManifest
from datasets.writer import DatasetWriter
from replays.ttr import key_sequences_per_piece, parse_ttr, parse_ttrm, replay_to_samples

TOPK_ACTIONS = 5
REPLAY_SUFFIXES = (".ttr", ".ttrm")


def _to_writer_sample(sample) -> dict[str, np.ndarray]:
    """把 ReplaySample 轉成 datasets/writer.py 的 SAMPLE_KEYS 格式。"""

    topk_actions = np.full(TOPK_ACTIONS, -1, dtype=np.int16)
    topk_scores = np.full(TOPK_ACTIONS, -np.inf, dtype=np.float32)
    topk_actions[0] = sample.action
    topk_scores[0] = 1.0
    return {
        "board": sample.board,
        "vector": sample.vector,
        "mask": sample.mask,
        "action": np.int16(sample.action),
        "topk_actions": topk_actions,
        "topk_scores": topk_scores,
        "context": np.array([0, sample.frame, 0, 0], dtype=np.int32),
    }


def _load_replays(path: Path) -> list:
    """一個檔案可能有多局（.ttrm）。"""

    if path.suffix.lower() == ".ttrm":
        return list(parse_ttrm(path))
    return [parse_ttr(path)]


def process_file(path_str: str) -> dict:
    """解析單一錄影檔（可在 worker 行程執行）。回傳不落地、可 pickle 的結果。"""

    path = Path(path_str)
    result: dict = {"file": str(path), "entries": [], "samples": [], "keys": [], "reason": None}
    try:
        replays = _load_replays(path)
    except Exception as exc:  # noqa: BLE001 - 壞檔直接跳過並記錄
        result["entries"].append({"file": str(path), "valid": False, "reason": f"parse error: {exc}"})
        result["reason"] = f"parse error: {exc}"
        return result

    for replay in replays:
        try:
            samples, validation = replay_to_samples(replay)
        except Exception as exc:  # noqa: BLE001 - 單局壞掉不影響同檔其他局
            result["entries"].append(
                {"file": str(path), "replayid": getattr(replay, "replay_id", ""), "valid": False,
                 "reason": f"replay error: {exc}"}
            )
            continue
        result["entries"].append(
            {
                "file": str(path),
                "replayid": validation.replay_id,
                "username": validation.username,
                "gamemode": validation.gamemode,
                "valid": validation.valid,
                "reason": validation.reason,
                "pieces": validation.pieces,
                "expected_pieces": validation.expected_pieces,
                "lines": validation.lines,
                "expected_lines": validation.expected_lines,
                "samples": len(samples),
            }
        )
        if validation.valid and samples:
            result["samples"].extend(_to_writer_sample(sample) for sample in samples)
        else:
            for seq in key_sequences_per_piece(replay):
                result["keys"].append(
                    {"replayid": replay.replay_id, "username": replay.username, **seq}
                )
    return result


def convert(
    paths: list[Path],
    *,
    out: str,
    name: str = "replay-human-v1",
    shard_size: int = 5000,
    workers: int = 1,
) -> dict:
    """轉換多個錄影，寫入 datasets/<out>，回傳摘要。"""

    out_root = Path(out)
    out_root.mkdir(parents=True, exist_ok=True)
    writer = DatasetWriter(
        out_root,
        name=name,
        formats=("npz",),
        shard_size=shard_size,
        config={"source": "tetrio-replay", "validated_only": True},
        generator="replay-human",
    )
    report: list[dict] = []
    key_sequences_path = out_root / "key_sequences.jsonl"
    if key_sequences_path.exists():
        key_sequences_path.unlink()
    total_samples = 0
    ordered = sorted(str(p) for p in paths)

    def consume(result: dict, done: int, total: int) -> None:
        nonlocal total_samples
        report.extend(result["entries"])
        for sample in result["samples"]:
            writer.add(sample)
        total_samples += len(result["samples"])
        if result["keys"]:
            with key_sequences_path.open("a", encoding="utf-8") as handle:
                for seq in result["keys"]:
                    handle.write(json.dumps(seq, ensure_ascii=False) + "\n")
        if result["samples"]:
            first = result["entries"][0] if result["entries"] else {}
            print(
                f"[replay] OK   {done}/{total} {Path(result['file']).name} "
                f"({first.get('username', '?')})：{len(result['samples'])} 樣本",
                flush=True,
            )
        else:
            reason = result.get("reason") or (result["entries"][0].get("reason") if result["entries"] else "no samples")
            print(f"[replay] 跳過 {done}/{total} {Path(result['file']).name}：{reason}", flush=True)

    if workers and workers > 1:
        with mp.Pool(processes=workers) as pool:
            for done, result in enumerate(pool.imap_unordered(process_file, ordered, chunksize=2), start=1):
                consume(result, done, len(ordered))
    else:
        for done, path in enumerate(ordered, start=1):
            consume(process_file(path), done, len(ordered))

    manifest: DatasetManifest = writer.close()
    report_path = out_root / "replay_validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "root": str(out_root),
        "num_samples": total_samples,
        "num_shards": manifest.num_shards,
        "replays_total": len(report),
        "replays_valid": sum(1 for item in report if item.get("valid")),
        "report": str(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="把 .ttr / .ttrm 錄影轉成 IL 資料集")
    parser.add_argument("--input", default=None, help="錄影目錄（含 *.ttr / *.ttrm）")
    parser.add_argument("--replay", default=None, help="單一錄影檔")
    parser.add_argument("--out", default="datasets/replay-human-v1", help="輸出資料集目錄")
    parser.add_argument("--name", default="replay-human-v1")
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=1, help="平行解析的行程數（建議核心數 - 1）")
    args = parser.parse_args()

    paths: list[Path] = []
    if args.replay:
        paths.append(Path(args.replay))
    if args.input:
        root = Path(args.input)
        for suffix in REPLAY_SUFFIXES:
            paths.extend(sorted(root.rglob(f"*{suffix}")))
    if not paths:
        raise SystemExit("請指定 --input 目錄或 --replay 檔案")
    convert(paths, out=args.out, name=args.name, shard_size=args.shard_size, workers=args.workers)


if __name__ == "__main__":
    main()
