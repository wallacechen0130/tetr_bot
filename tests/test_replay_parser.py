"""TETR.IO .ttr 解析與重播測試。

用自製的 synthetic 錄影驗證整條鏈（HumanSim 產生 → .ttr →
解析 → 重播 → 驗證通過、樣本正確）。真實錄影（40L/Zenith）
目前重播驗證未通過，見 docs/13_replay_il.md；這裡只測
格式與重播機制本身，不依賴外部檔案。
"""

from __future__ import annotations

import json

from envs.engine.human_sim import TTR_KEY_TO_ACTION
from replays.ttr import key_sequences_per_piece, parse_ttr, replay_to_samples


def _synthetic_ttr(*, seed: int = 42, pieces: int = 12) -> dict:
    """用 HumanSim 產生一局並記錄成 .ttr dict（與 scripts 測試同一邏輯）。"""

    from envs.engine.human_sim import HumanConfig, HumanSimulator
    from envs.engine.rules import load_ruleset

    cfg = HumanConfig(
        rules=load_ruleset(), mode="40l", seed=seed, time_limit=None, target_lines=40,
        das_frames=10.0, arr_frames=0.0, soft_drop_multiplier=20.0, no_szo=False,
        gravity_cells_per_second=1.2,
    )
    sim = HumanSimulator(cfg, seed=seed)
    events = [{"frame": 0, "type": "start", "data": {}}]
    frame = 0
    while not sim.top_out and not sim.completed() and sim.pieces_placed < pieces:
        for key in ("moveLeft", "hardDrop"):
            action = TTR_KEY_TO_ACTION[key]
            events.append({"frame": frame, "type": "keydown", "data": {"key": key, "subframe": 0}})
            events.append({"frame": frame + 1, "type": "keyup", "data": {"key": key, "subframe": 0}})
            sim.step_held({action}, {action})
            frame += 1
    events.append({"frame": frame, "type": "end", "data": {"reason": "topout"}})
    return {
        "id": "synthetic-test",
        "gamemode": "40l",
        "users": [{"username": "synthetic"}],
        "version": 1,
        "replay": {
            "frames": frame,
            "events": events,
            "options": {
                "seed": seed,
                "handling": {"arr": 0, "das": 10, "dcd": 0, "sdf": 20},
                "objective_count": 40,
                "no_szo": False,
                "allow180": True,
            },
            "results": {
                "stats": {"piecesplaced": sim.pieces_placed, "lines": sim.lines_total},
            },
        },
    }


def test_parse_ttr_fields() -> None:
    replay = parse_ttr(_synthetic_ttr())
    assert replay.replay_id == "synthetic-test"
    assert replay.gamemode == "40l"
    assert replay.username == "synthetic"
    assert replay.seed == 42
    assert replay.handling["das"] == 10
    assert replay.expected_pieces is not None


def test_parse_ttr_from_json_text() -> None:
    replay = parse_ttr(json.dumps(_synthetic_ttr()))
    assert replay.replay_id == "synthetic-test"


def test_replay_round_trip_validates() -> None:
    replay = parse_ttr(_synthetic_ttr())
    samples, validation = replay_to_samples(replay)
    assert validation.valid, validation.reason
    assert validation.pieces == validation.expected_pieces
    assert len(samples) > 0
    for sample in samples:
        assert sample.board.shape == (2, 20, 10)
        assert sample.vector.shape == (89,)
        assert sample.mask.shape == (9,)
        assert 0 <= sample.action < 9


def test_key_sequences_per_piece() -> None:
    replay = parse_ttr(_synthetic_ttr())
    sequences = key_sequences_per_piece(replay)
    assert len(sequences) > 0
    assert all(seq["keys"][-1] == "hard_drop" for seq in sequences)


def test_replay_validation_rejects_mismatch() -> None:
    data = _synthetic_ttr()
    data["replay"]["results"]["stats"]["piecesplaced"] = 9999
    replay = parse_ttr(data)
    samples, validation = replay_to_samples(replay)
    assert not validation.valid
    assert samples == []


def test_parse_ttrm_league_rounds() -> None:
    """Tetra League .ttrm：rounds x 2 players，各自一個 Replay。"""

    from replays.ttr import parse_ttrm

    def player(name: str, seed: int) -> dict:
        return {
            "username": name,
            "replay": {
                "frames": 10,
                "events": [{"frame": 0, "type": "start", "data": {}}],
                "options": {"seed": seed, "handling": {"das": 5, "arr": 0, "sdf": 41}},
                "results": {"stats": {"piecesplaced": 3, "lines": 1}},
            },
        }

    data = {
        "id": "league-test",
        "gamemode": "league",
        "users": [{"username": "a"}, {"username": "b"}],
        "replay": {
            "leaderboard": [],
            "rounds": [[player("a", 7), player("b", 7)], [player("a", 9), player("b", 9)]],
        },
    }
    replays = parse_ttrm(data)
    assert len(replays) == 4
    assert [r.username for r in replays] == ["a", "b", "a", "b"]
    assert [r.seed for r in replays] == [7, 7, 9, 9]
    assert all(r.gamemode == "league" for r in replays)
