"""抓取 TETR.IO 榜單前 100 名的公開錄影（離線、唯讀、不登入）。

資料來源：
* 榜單：Tetra Channel API（官方文件 https://tetr.io/about/api/）
  - Quick Play（Zenith）：GET https://ch.tetr.io/api/records/zenith_global?limit=100
  - Expert Quick Play：.../zenithex_global?limit=100
  - 40 LINES：.../40l_global?limit=100
  每筆紀錄有 replayid、使用者名稱、成績。官方速率限制約 1 req/秒，
  榜單快取 10 分鐘，本腳本預設每次請求間隔 1.2 秒。
* 錄影檔：社群儲存 GET https://inoue.szy.lol/api/replay/{replayid}
  （TetraStats 使用的來源；404 = 找不到、403 = 拒絕）。
  也可以在 https://tetr.io/#r:{replayid} 觀看。

用法：
    python scripts/fetch_replays.py --mode zenith --limit 100 --out replays/zenith-top100
    python scripts/fetch_replays.py --mode 40l --limit 100 --out replays/40l-top100
    python scripts/fetch_replays.py --replay-id 25bf3326f56d --out replays/single

輸出：每個錄影存成 {out}/{replayid}.ttr，另有 manifest.json
（榜單名次、使用者、成績、下載時間、檔案大小、是否成功）。
已下載的檔案預設跳過（--force 可重抓）。本腳本不登入、不玩線上、
不送任何輸入到遊戲；只讀取公開榜單與公開錄影。
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

CHANNEL_API = "https://ch.tetr.io/api"
REPLAY_API = "https://inoue.szy.lol/api/replay"

MODES: dict[str, str] = {
    "zenith": "zenith_global",  # Quick Play（使用者說的「legend board」即此榜）
    "zenithex": "zenithex_global",  # Expert Quick Play
    "40l": "40l_global",
    "blitz": "blitz_global",
}

USER_AGENT = "tetr_bot replay fetcher (offline research, contact: wallacechen0130)"


def _get_json(url: str, *, timeout: float = 30.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_bytes(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_leaderboard(mode: str, *, limit: int = 100) -> list[dict]:
    """抓榜單，回傳每筆的 {replayid, username, ...}（依名次排序）。"""

    board = MODES[mode]
    data = _get_json(f"{CHANNEL_API}/records/{board}?limit={limit}")
    entries = data.get("data", {}).get("entries", []) if isinstance(data, dict) else []
    records = []
    for rank, entry in enumerate(entries, start=1):
        replay_id = entry.get("replayid")
        if not replay_id:
            continue
        user = entry.get("user", {}) or {}
        records.append(
            {
                "rank": rank,
                "replayid": str(replay_id),
                "username": user.get("username"),
                "user_id": user.get("_id"),
                "record": {k: entry.get(k) for k in ("apm", "pps", "vs", "time", "score", "level") if entry.get(k) is not None},
            }
        )
    return records


def download_replay(replay_id: str, out_dir: Path, *, force: bool = False) -> dict:
    """下載單一錄影，回傳結果 dict（含成功/失敗原因）。"""

    target = out_dir / f"{replay_id}.ttr"
    if target.exists() and not force:
        return {"replayid": replay_id, "status": "skipped", "path": str(target), "bytes": target.stat().st_size}
    try:
        payload = _get_bytes(f"{REPLAY_API}/{replay_id}")
        target.write_bytes(payload)
        # 順便驗證是合法 JSON，避免把錯誤頁面存成 .ttr。
        json.loads(payload.decode("utf-8"))
        return {"replayid": replay_id, "status": "ok", "path": str(target), "bytes": len(payload)}
    except urllib.error.HTTPError as exc:
        return {"replayid": replay_id, "status": f"http_{exc.code}", "path": str(target), "bytes": 0}
    except Exception as exc:  # noqa: BLE001 - 網路錯誤種類多，統一記錄
        return {"replayid": replay_id, "status": f"error:{exc}", "path": str(target), "bytes": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取 TETR.IO 榜單前 N 名的公開錄影")
    parser.add_argument("--mode", choices=sorted(MODES), default="zenith", help="榜單模式（預設 Quick Play）")
    parser.add_argument("--limit", type=int, default=100, help="抓前幾名（預設 100）")
    parser.add_argument("--out", default=None, help="輸出目錄（預設 replays/<mode>-top<limit>）")
    parser.add_argument("--replay-id", default=None, help="只抓單一錄影 ID（忽略 --mode/--limit）")
    parser.add_argument("--delay", type=float, default=1.2, help="每次請求間隔秒數（預設 1.2，遵守 1 req/秒）")
    parser.add_argument("--force", action="store_true", help="已下載的也重抓")
    args = parser.parse_args()

    out_dir = Path(args.out or (f"replays/{args.mode}-top{args.limit}" if not args.replay_id else "replays/single"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.replay_id:
        result = download_replay(args.replay_id, out_dir, force=args.force)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"[fetch] 榜單 {args.mode} 前 {args.limit} 名 → {out_dir}")
    records = fetch_leaderboard(args.mode, limit=args.limit)
    print(f"[fetch] 榜單取得 {len(records)} 筆（含 replayid）")
    time.sleep(args.delay)

    manifest: list[dict] = []
    for record in records:
        result = download_replay(record["replayid"], out_dir, force=args.force)
        manifest.append({**record, **result, "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(
            f"[fetch] #{record['rank']:>3} {str(record['username']):<16} {record['replayid']} "
            f"{result['status']} {result['bytes']} bytes",
            flush=True,
        )
        time.sleep(args.delay)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for item in manifest if item["status"] == "ok")
    skipped = sum(1 for item in manifest if item["status"] == "skipped")
    failed = [item for item in manifest if item["status"] not in ("ok", "skipped")]
    print(f"[fetch] 完成：ok={ok} skipped={skipped} failed={len(failed)}")
    for item in failed:
        print(f"[fetch] 失敗：#{item['rank']} {item['username']} {item['replayid']} {item['status']}")


if __name__ == "__main__":
    main()
