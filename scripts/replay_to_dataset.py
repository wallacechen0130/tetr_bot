"""把 .ttr 錄影轉成 IL 資料集（datasets/ 格式）。

流程：
1. 讀取 scripts/fetch_replays.py 抓下來的 .ttr（或 --replay 指定的檔案）。
2. 用 replays/ttr.py 逐幀重播每一局，產生 (state, 低階動作) 樣本。
3. **只有最終統計驗證通過的錄影才採納**（pieces/lines 與錄影的
   results.stats 一致）。驗證不通過的錄影不進 IL 資料集，只把
   每顆方塊的按鍵序列寫成 key_sequences.jsonl（不含棋盤狀態，
   不能直接當 IL 樣本，僅供日後參考）。
4. 寫成 datasets/ 格式（npz shards + manifest.json，SAMPLE_KEYS 與
   heuristic 資料集相同，但 action 是 9 維低階動作、mask 是 9 維、
   vector 是 89 維），可直接給 configs/il_human.yaml 訓練。

目前狀態（2026-12-12，human-control-il-ppo 分支）：
實測兩局 40L（kwikscoper、westl）與一局 Zenith（icly）重播驗證
皆未通過：模擬器跑出來的 pieces/lines 與錄影最終統計對不上
（例如 kwikscoper：模擬 15 顆 / 0 行，錄影 100 顆 / 40 行）。
已排除：事件解析（自製 synthetic 錄影可完整驗證通過）、
Park-Miller RNG（與 lemoncove 文件、tetrio-tui 兩個獨立實作一致）、
DAS/ARR/重力/幀位移（多種取值皆未通過）、錄影來源（兩個 mirror
的檔案位元組一致）。獨立的 tetrio-tui 引擎重播同一局也失敗
（58 顆 / 0 行），所以問題不在本專案的引擎，而在錄影重建的
某個未解環節（可能與 stride 模式的種子或開局有關）。
因此本腳本預設「驗證不通過就不採納」，不會把錯誤的 (state, action)
餵給 IL；同時保留 key-sequence 資料與完整驗證報告，待重建問題
解開後再重跑即可產出資料集。

用法：
    python scripts/replay_to_dataset.py --input replays/zenith-top100 --out datasets/replay-human-v1
    python scripts/replay_to_dataset.py --replay /tmp/test_40l.ttr --out datasets/replay-human-v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from datasets.manifest import DatasetManifest
from datasets.writer import DatasetWriter
from replays.ttr import key_sequences_per_piece, parse_ttr, replay_to_samples

TOPK_ACTIONS = 5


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


def convert(paths: list[Path], *, out: str, name: str = "replay-human-v1", shard_size: int = 5000) -> dict:
    """轉換多個 .ttr，寫入 datasets/<out>，回傳摘要。"""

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

    for path in sorted(paths):
        try:
            replay = parse_ttr(path)
        except Exception as exc:  # noqa: BLE001 - 壞檔直接跳過並記錄
            report.append({"file": str(path), "valid": False, "reason": f"parse error: {exc}"})
            continue
        samples, validation = replay_to_samples(replay)
        entry = {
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
        report.append(entry)
        if validation.valid and samples:
            for sample in samples:
                writer.add(_to_writer_sample(sample))
            total_samples += len(samples)
            print(f"[replay] OK   {validation.username} {validation.replay_id}：{len(samples)} 樣本")
        else:
            # 驗證不通過：只保留按鍵序列（不含棋盤），不進 IL 資料集。
            sequences = key_sequences_per_piece(replay)
            with key_sequences_path.open("a", encoding="utf-8") as handle:
                for seq in sequences:
                    handle.write(
                        json.dumps(
                            {"replayid": replay.replay_id, "username": replay.username, **seq},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(
                f"[replay] 跳過 {validation.username} {validation.replay_id}：{validation.reason}，"
                f"已保留 {len(sequences)} 段按鍵序列"
            )

    manifest: DatasetManifest = writer.close()
    report_path = out_root / "replay_validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "root": str(out_root),
        "num_samples": total_samples,
        "num_shards": manifest.num_shards,
        "replays_total": len(report),
        "replays_valid": sum(1 for item in report if item["valid"]),
        "report": str(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="把 .ttr 錄影轉成 IL 資料集")
    parser.add_argument("--input", default=None, help="錄影目錄（含 *.ttr）")
    parser.add_argument("--replay", default=None, help="單一 .ttr 檔案")
    parser.add_argument("--out", default="datasets/replay-human-v1", help="輸出資料集目錄")
    parser.add_argument("--name", default="replay-human-v1")
    parser.add_argument("--shard-size", type=int, default=5000)
    args = parser.parse_args()

    paths: list[Path] = []
    if args.replay:
        paths.append(Path(args.replay))
    if args.input:
        paths.extend(sorted(Path(args.input).glob("*.ttr")))
    if not paths:
        raise SystemExit("請指定 --input 目錄或 --replay 檔案")
    convert(paths, out=args.out, name=args.name, shard_size=args.shard_size)


if __name__ == "__main__":
    main()
