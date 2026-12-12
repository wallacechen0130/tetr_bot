"""TETR.IO .ttr 錄影解析與重播（離線，唯讀公開資料）。

資料來源（全部公開，不需要登入、不碰線上對戰）：
* 榜單：Tetra Channel API
  ``GET https://ch.tetr.io/api/records/zenith_global?limit=100``
  （Quick Play）、``zenithex_global``（Expert Quick Play）、
  ``40l_global``（40 LINES）。每筆紀錄有 ``replayid``。
  官方文件：https://tetr.io/about/api/
  速率限制：約 1 req/秒，請遵守快取時間（榜單 10 分鐘）。
* 錄影檔：社群儲存 ``GET https://inoue.szy.lol/api/replay/{replayid}``
  （TetraStats 使用的來源；404 = 找不到、403 = 拒絕）。
  也可以在 https://tetr.io/#r:{replayid} 觀看。

.ttr 是 JSON 純文字：
* 頂層：id、gamemode、ts、users、replay、version。
* replay：frames（60fps 總幀數）、events、options、results。
* events：frame、type、data。type 有 start / end / keydown / keyup /
  ige（in-game events，zenith 才有）。keydown/keyup 的 data 是
  {key, subframe, hoisted?}，key 名稱是 moveLeft / moveRight /
  rotateCW / rotateCCW / rotate180 / softDrop / hardDrop / hold。
* options：seed、handling{arr, das, dcd, sdf}、bagtype、no_szo、
  spinbonuses、objective（40L：objective_type=lines、count=40）。
* results.stats：lines、piecesplaced、inputs、holds、finaltime、
  clears、garbage{received, sent}、finesse{perfectpieces, faults}。

重播原理：用錄影的 seed（Park-Miller RNG，見 envs/engine/rng.py）
產生與原局完全相同的方塊順序，再把每幀的 keydown/keyup 餵進
HumanSimulator（按住語意 + DAS/ARR + 錄影的 handling），逐幀重建
人類每一顆方塊落子前的棋盤狀態，產生 (state, 低階動作) IL 樣本。

限制（誠實說明）：
* 40L：沒有垃圾行、沒有對手，完全可重建；以最終 lines/pieces/
  finaltime 驗證，通過才採納樣本。
* Zenith / Quick Play：bagtype="zenith" 經實證等同標準 7-bag
  （見 envs/engine/rng.py）。對手垃圾以 IGE 事件進 pending
  佇列（消行取消、沒消行 tank、messiness 洞 RNG），但
  windup/Surge 等完整規則仍是近似，2026-12-12 實測 icly
  重播 197 顆 / 72 行（期望 3190 / 1863），完整驗證未通過；
  驗證不通過的錄影不採納，只保留按鍵序列供日後參考。
* 本模組只讀取公開錄影，不登入、不玩線上、不送任何輸入到遊戲。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from envs.engine.human_sim import HUMAN_ACTION_INDEX, TTR_KEY_TO_ACTION, HumanConfig, HumanSimulator
from envs.engine.rules import load_ruleset
from envs.gym.obs_encoder import ObservationEncoder, human_vector_from_observation


@dataclass
class ReplayEvent:
    frame: int
    type: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Replay:
    replay_id: str
    gamemode: str
    username: str | None
    seed: int
    handling: dict[str, Any]
    options: dict[str, Any]
    frames: int
    events: list[ReplayEvent]
    results: dict[str, Any]

    @property
    def stats(self) -> dict[str, Any]:
        return self.results.get("stats", {})

    @property
    def expected_pieces(self) -> int | None:
        value = self.stats.get("piecesplaced")
        return int(value) if value is not None else None

    @property
    def expected_lines(self) -> int | None:
        value = self.stats.get("lines")
        return int(value) if value is not None else None


def parse_ttr(data: dict[str, Any] | str | bytes | Path) -> Replay:
    """解析 .ttr（dict / JSON 字串 / 檔案路徑）。"""

    if isinstance(data, Path):
        raw = json.loads(data.read_text(encoding="utf-8"))
    elif isinstance(data, str) and len(data) < 512 and "\n" not in data:
        # 短字串且無換行：可能是檔案路徑（例如 "/tmp/xxx.ttr"）。
        path = Path(data)
        try:
            is_path = path.exists()
        except OSError:
            is_path = False
        raw = json.loads(path.read_text(encoding="utf-8")) if is_path else json.loads(data)
    elif isinstance(data, (str, bytes)):
        raw = json.loads(data)
    else:
        raw = data
    replay = raw["replay"]
    options = dict(replay.get("options", {}))
    users = raw.get("users", [])
    username = users[0].get("username") if users else None
    events = [
        ReplayEvent(frame=int(e.get("frame", 0)), type=str(e.get("type", "")), data=dict(e.get("data", {})))
        for e in replay.get("events", [])
    ]
    return Replay(
        replay_id=str(raw.get("id", "")),
        gamemode=str(raw.get("gamemode", "")),
        username=username,
        seed=int(options.get("seed", 0)),
        handling=dict(options.get("handling", {})),
        options=options,
        frames=int(replay.get("frames", 0)),
        events=events,
        results=dict(replay.get("results", {})),
    )



def parse_ttrm(data: dict[str, Any] | str | bytes | Path) -> list[Replay]:
    """解析 .ttrm（Tetra League 1v1 多人錄影，2026-12-12 實測）。

    結構：頂層 id/gamemode="league"/ts/users[2]/replay/version，
    replay = {leaderboard[2], rounds: [[player, player], ...]}，
    每個 player 帶自己的 replay{frames, events, options, results}。
    同一 round 兩位玩家 seed 相同、handling 各自不同，options
    無 bagtype（預設 7-bag）、無 messiness 欄位。回傳每個
    player-round 一個 Replay，可直接餵 replay_to_samples；
    兩位玩家的樣本分開抽，不要混在同一個 sim。
    """

    if isinstance(data, Path):
        raw = json.loads(data.read_text(encoding="utf-8"))
    elif isinstance(data, (str, bytes)):
        raw = json.loads(data)
    else:
        raw = data
    out: list[Replay] = []
    for round_players in raw["replay"].get("rounds", []):
        for player in round_players:
            replay = player["replay"]
            options = dict(replay.get("options", {}))
            out.append(
                Replay(
                    replay_id=str(raw.get("id", "")),
                    gamemode=str(raw.get("gamemode", "league")),
                    username=player.get("username"),
                    seed=int(options.get("seed", 0)),
                    handling=dict(options.get("handling", {})),
                    options=options,
                    frames=int(replay.get("frames", 0)),
                    events=[
                        ReplayEvent(
                            frame=int(e.get("frame", 0)),
                            type=str(e.get("type", "")),
                            data=dict(e.get("data", {})),
                        )
                        for e in replay.get("events", [])
                    ],
                    results=dict(replay.get("results", {})),
                )
            )
    return out


def _parse_grace(raw: Any) -> tuple[float, ...] | None:
    """TEMP_zenith_grace 是 JSON 字串陣列（錄影 options 實測）。"""

    if raw is None:
        return None
    try:
        values = json.loads(raw) if isinstance(raw, str) else list(raw)
        return tuple(float(v) for v in values)
    except (ValueError, TypeError):
        return None


def _split_frames(replay: Replay) -> tuple[int, ...]:
    """results.stats.zenith.splits（毫秒）-> 到達各樓層的幀數。

    splits 長度 9 = 到達 floor 2..10 的時間。用來估計垃圾 grace
    依樓層的延遲；這是錄影本身記錄的資料，不是外部推測。
    """

    zenith = replay.stats.get("zenith", {}) if isinstance(replay.stats, dict) else {}
    splits = zenith.get("splits") or []
    return tuple(int(round(float(ms) / 1000.0 * 60.0)) for ms in splits)


def build_sim_from_replay(replay: Replay, *, rules_path: str = "configs/rules_tetrio.yaml") -> HumanSimulator:
    """依錄影的 seed / handling / bagtype / 模式建立 HumanSimulator。

    bagtype 必須讀：``"zenith"`` 經實證等同標準 7-bag（見
    envs/engine/rng.py），其他型別（14-bag、classic 等）走
    各自的 bag。重力用 options.g（格/幀）；Zenith 錄影通常
    不帶 g，預設 0.05（Quick Play preset），40L 預設 0.02。
    gincrease 是重力每幀的增量。SDF 41 是瞬降、不是倍率，
    所以 handling.sdf 原樣傳給模擬器。
    """

    handling = replay.handling
    options = replay.options
    mode = "40l" if replay.gamemode in ("40l", "40lines") else "survival"
    target_lines = None
    if mode == "40l":
        target_lines = int(options.get("objective_count", 40) or 40)
    is_zenith = bool(options.get("zenith")) or options.get("bagtype") == "zenith"
    is_league = replay.gamemode in ("league", "versus")
    gravity_cpf = float(options.get("g", 0.05 if is_zenith else 0.02) or 0.02)
    config = HumanConfig(
        rules=load_ruleset(rules_path),
        mode=mode,
        seed=replay.seed,
        time_limit=None,
        target_lines=target_lines,
        das_frames=float(handling.get("das", 10)),
        arr_frames=float(handling.get("arr", 0)),
        dcd_frames=float(handling.get("dcd", 0) or 0),
        cancel_das=bool(handling.get("cancel", True)),
        sdf=float(handling.get("sdf", 20) or 20),
        safelock=bool(handling.get("safelock", False)),
        gravity_cells_per_second=gravity_cpf * 60.0,
        # gincrease 是「每秒」增加量（格/幀/秒），逐幀增量要除以 60。
        gravity_increase_per_frame=float(options.get("gincrease", 0) or 0) / 60.0,
        # gmargin：League 7200 幀後重力才開始增加（options 實測）。
        gravity_margin_frames=int(options.get("gmargin", 0) or 0),
        garbage_margin_frames=int(options.get("garbagemargin", 0) or 0)
        if int(options.get("garbagemargin", 0) or 0) < 10**8
        else 0,
        garbage_multiplier_increase_per_frame=float(
            options.get("garbageincrease", 0) or 0
        )
        / 60.0,
        garbage_mode="league" if is_league else "zenith",
        clutch=is_league or is_zenith,
        tetrio_spawn=True,
        garbage_netting=is_league,
        may20g=bool(handling.get("may20g", True)),
        bagtype=str(options.get("bagtype", "7-bag") or "7-bag"),
        no_szo=bool(options.get("no_szo", False)),
        replay_garbage=is_zenith or replay.gamemode in ("versus", "royale", "league"),
        # League preset：garbagecap=8（tank 上限）、garbagecapmax=40；
        # options 只記錄非預設值，所以 League 錄影兩者都缺席。
        garbage_cap=int(options.get("garbagecap", 8) or 8),
        # League options 不記錄 messiness（用預設）：標準 multiplayer 是
        # "change on attack"——同一攻擊同洞、換攻擊換洞。2026-12-12 用
        # Triangle oracle 掃描 412 player-rounds：change=1.0/inner=0
        # 通過率 25.0%，change=0.1/inner=0.04（Zenith 值）只有 13.8%。
        messiness_change=float(
            options.get("messiness_change", 1.0 if is_league else 0.1)
        ),
        messiness_inner=float(
            options.get("messiness_inner", 0.0 if is_league else 0.04)
        ),
        messiness_nosame=bool(options.get("messiness_nosame", True)),
        messiness_timeout_frames=(
            int(options["messiness_timeout"])
            if options.get("messiness_timeout")
            else None
        ),
        opener_phase=int(options.get("openerphase", 14) or 0),
        # QUICK PLAY 用 rng 進位，其他 multiplayer 用 down（TetrisWiki）；
        # League options 不記錄 roundmode，缺席即 down。
        roundmode=str(
            options.get("roundmode", "rng" if is_zenith else "down") or "down"
        ),
        spin_bonuses=str(options.get("spinbonuses", "all-mini+") or "all-mini+"),
        allclear_garbage=int(options.get("allclear_garbage", 3) or 3),
        allclear_b2b=int(options.get("allclear_b2b", 2) or 0),
        # b2bcharge_base 只在 allspin_reversed 出現（=3）；QP 一般 Surge
        # 起始 1 行、reversed 起始 4 行（TetrisWiki），故 +1。
        b2b_charge_base=int(options.get("b2bcharge_base", 0) or 0) + 1,
        receive_multiplier=float(options.get("receivemultiplier", 1) or 1),
        cancel_multiplier=float(options.get("cancelmultiplier", 1) or 1),
        zenith_grace_seconds=_parse_grace(options.get("TEMP_zenith_grace")),
        floor_split_frames=_split_frames(replay),
    )
    return HumanSimulator(config, seed=replay.seed)


@dataclass
class ReplaySample:
    """一筆 IL 樣本：落子前的觀測 + 人類本幀按下的低階動作。"""

    board: np.ndarray  # (2, 20, 10) uint8
    vector: np.ndarray  # (89,) float16
    mask: np.ndarray  # (9,) uint8
    action: int
    frame: int
    piece_index: int


@dataclass
class ReplayValidation:
    replay_id: str
    username: str | None
    gamemode: str
    valid: bool
    reason: str
    pieces: int
    expected_pieces: int | None
    lines: int
    expected_lines: int | None
    samples: int


def replay_to_samples(
    replay: Replay,
    *,
    encoder: ObservationEncoder | None = None,
    rules_path: str = "configs/rules_tetrio.yaml",
    max_frames: int | None = None,
) -> tuple[list[ReplaySample], ReplayValidation]:
    """重播一局 .ttr，產生 (state, 低階動作) 樣本並驗證最終統計。

    樣本只在「本幀有新按下的鍵」時產生（keydown 的那一幀）：
    觀測是按鍵前的棋盤狀態，動作是該鍵。按住方向鍵的自動重複
    （DAS/ARR）由模擬器內部處理，不產生額外樣本。
    """

    encoder = encoder or ObservationEncoder()
    sim = build_sim_from_replay(replay, rules_path=rules_path)

    # 事件按幀分組
    by_frame: dict[int, list[ReplayEvent]] = {}
    for event in replay.events:
        by_frame.setdefault(event.frame, []).append(event)

    samples: list[ReplaySample] = []
    total_frames = replay.frames if max_frames is None else min(replay.frames, max_frames)
    piece_index = 0
    last_pieces = 0
    ended = False

    for frame in range(total_frames + 1):
        pressed_ordered: list[tuple[float, str]] = []
        frame_events: list[tuple] = []
        last_subframe = 0.0
        for event in by_frame.get(frame, []):
            if event.type in ("keydown", "keyup"):
                key = str(event.data.get("key", ""))
                action = TTR_KEY_TO_ACTION.get(key)
                if action:
                    subframe = float(event.data.get("subframe", 0) or 0)
                    last_subframe = subframe
                    frame_events.append(
                        (subframe, event.type, action, bool(event.data.get("hoisted", False)))
                    )
                    if event.type == "keydown":
                        pressed_ordered.append((subframe, action))
            elif event.type == "ige":
                data = event.data.get("data", {})
                if event.data.get("type") == "interaction" and data.get("type") == "garbage":
                    # IGE amt 是攻擊量，先進 pending 佇列：消行可取消、
                    # 沒消行才 tank 落下，洞欄位由 messiness RNG 決定，
                    # 不是直接把 amt 行立刻塞進棋盤。League 的 amt 是
                    # 實值（無 Zenith 倍率），但要等 interaction_confirm
                    # 後 +20 幀（garbagespeed）才可 tank。IGE 沒有
                    # subframe，依事件清單順序排在前一個按鍵之後執行：
                    # 同幀 hardDrop 鎖定後才到的 IGE 要跟剛送出的攻擊
                    # netting，不能被該次消行取消。
                    frame_events.append(
                        (
                            last_subframe,
                            "ige",
                            "garbage",
                            False,
                            lambda s, d=dict(data), f=frame: s.receive_garbage_ige(
                                int(d.get("amt", 0) or 0),
                                frame=f,
                                hole_x=d.get("x"),
                                iid=d.get("iid"),
                                ackiid=d.get("ackiid"),
                            ),
                        )
                    )
                elif (
                    event.data.get("type") == "interaction_confirm"
                    and data.get("type") == "garbage"
                ):
                    frame_events.append(
                        (
                            last_subframe,
                            "ige",
                            "garbage_confirm",
                            False,
                            lambda s, d=dict(data), f=frame: s.confirm_garbage_ige(
                                int(d.get("iid", -1)), frame=f
                            ),
                        )
                    )
            elif event.type == "end":
                ended = True
                break
        pressed_ordered.sort(key=lambda item: item[0])
        # 先記錄本幀按鍵前的觀測，再推進一幀。同一幀有多個 keydown 時，
        # 只取 subframe 最早的那一個當樣本（同一 obs 配多個不同動作會變成
        # 互相衝突的標籤）；其餘的鍵仍會在下面一起餵進模擬器。
        if pressed_ordered:
            action_name = pressed_ordered[0][1]
            snapshot = sim.snapshot()
            obs = encoder.encode(snapshot, np.zeros(80, dtype=np.int8))
            grid = sim.board_with_piece()
            visible = grid[grid.shape[0] - encoder.visible_rows :]
            obs["board"][0] = (visible != 0).astype(np.float32)
            mask = np.ones(9, dtype=np.uint8)
            if not sim.hold_available:
                mask[HUMAN_ACTION_INDEX["hold"]] = 0
            obs["action_mask"] = mask.astype(np.int8)
            samples.append(
                ReplaySample(
                    board=obs["board"].astype(np.uint8),
                    vector=human_vector_from_observation(obs).astype(np.float16),
                    mask=mask,
                    action=HUMAN_ACTION_INDEX[action_name],
                    frame=frame,
                    piece_index=piece_index,
                )
            )
        events_out = sim.step_events(frame_events)
        if sim.pieces_placed != last_pieces:
            piece_index = sim.pieces_placed
            last_pieces = sim.pieces_placed
        if sim.top_out or sim.completed() or ended:
            break

    expected_pieces = replay.expected_pieces
    expected_lines = replay.expected_lines
    valid = True
    reasons: list[str] = []
    if expected_pieces is not None and sim.pieces_placed != expected_pieces:
        valid = False
        reasons.append(f"pieces {sim.pieces_placed} != {expected_pieces}")
    if expected_lines is not None and sim.lines_total != expected_lines:
        valid = False
        reasons.append(f"lines {sim.lines_total} != {expected_lines}")
    validation = ReplayValidation(
        replay_id=replay.replay_id,
        username=replay.username,
        gamemode=replay.gamemode,
        valid=valid,
        reason="; ".join(reasons) if reasons else "final stats match",
        pieces=sim.pieces_placed,
        expected_pieces=expected_pieces,
        lines=sim.lines_total,
        expected_lines=expected_lines,
        samples=len(samples) if valid else 0,
    )
    # 驗證不通過：樣本不可信（棋盤已對不上人類當時的棋盤），不採納。
    return (samples if valid else []), validation


def key_sequences_per_piece(replay: Replay) -> list[dict[str, Any]]:
    """不依賴棋盤重建的備用資料：每顆方塊的按鍵序列（以 hardDrop 分段）。

    即使某局因垃圾行延遲等因素無法完整驗證，這份按鍵序列本身
    仍是人類真實的操作節奏，可供日後分析或訓練按鍵序列模型；
    但它不含棋盤狀態，不能直接當 (state, action) IL 樣本。
    """

    sequences: list[dict[str, Any]] = []
    current: list[str] = []
    for event in replay.events:
        if event.type != "keydown":
            continue
        key = str(event.data.get("key", ""))
        action = TTR_KEY_TO_ACTION.get(key)
        if not action:
            continue
        current.append(action)
        if action == "hard_drop":
            sequences.append({"piece": len(sequences), "keys": list(current)})
            current = []
    if current:
        sequences.append({"piece": len(sequences), "keys": list(current), "incomplete": True})
    return sequences
