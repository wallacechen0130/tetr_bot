"""Tetra League 1v1 重播機制測試（公開規則，見 docs/14_replay_il.md §14.7）。

2026-12-12 用 Triangle.js（@haelp/teto，MIT）當 oracle 逐顆比對
412 個 League player-rounds 找出這些機制；修正後通過率由
28/412（6.8%）提升到 103/412（25.0%），與 oracle 本身相同。
"""

from envs.engine.human_sim import HumanConfig, HumanSimulator
from envs.engine.piece import Piece
from envs.engine.rules import classify_clear
from replays.ttr import Replay, build_sim_from_replay


def make_sim(**kwargs) -> HumanSimulator:
    cfg = HumanConfig(
        seed=12345,
        replay_garbage=True,
        garbage_mode="league",
        garbage_netting=True,
        tetrio_spawn=True,
        clutch=True,
        roundmode="down",
        allclear_garbage=5,
        allclear_b2b=1,
        b2b_charge_base=4,  # options.b2bcharge_base=3，+1
        messiness_change=1.0,
        messiness_inner=0.0,
        **kwargs,
    )
    return HumanSimulator(cfg, seed=12345)


def segments(sim, lines, *, prev_combo=0, prev_b2b=0, spin="none", pc=False, garbage_cleared=0):
    ct = classify_clear(lines, tspin=spin != "none", mini=spin == "mini")
    return sim._zenith_attack_segments(
        ct,
        lines=lines,
        prev_combo=prev_combo,
        prev_b2b=prev_b2b,
        perfect_clear=pc,
        spin_kind=spin,
        garbage_rows_cleared=garbage_cleared,
    )


def test_league_attack_table_single_sends_zero():
    sim = make_sim()
    # League 標準 versus：Single 0（Zenith 0-combo Single 送 1）
    assert segments(sim, 1) == []
    assert segments(sim, 2) == [1]
    assert segments(sim, 3) == [2]
    assert segments(sim, 4) == [4]
    assert segments(sim, 1, spin="full") == [2]
    assert segments(sim, 2, spin="full") == [4]
    assert segments(sim, 3, spin="full") == [6]
    # All Clear 獨立段 5 行（options.allclear_garbage=5）
    assert segments(sim, 4, pc=True) == [4, 5]


def test_league_surge_starts_at_four():
    sim = make_sim()
    # League B2B charging：streak 4 起始 Surge 4 行，streak 8 = 8 行
    segs = segments(sim, 2, prev_b2b=4)
    assert sum(segs[:-1]) == 4
    segs = segments(sim, 2, prev_b2b=8)
    assert sum(segs[:-1]) == 8
    # streak 中每擊 +1
    assert segments(sim, 4, prev_b2b=1) == [5]


def test_league_garbage_waits_for_confirm():
    sim = make_sim()
    sim.receive_garbage_ige(6, frame=100, iid=1, ackiid=0)
    # interaction 只是預告：未 confirm 前不可 tank
    assert sim._garbage_queue[0][0] >= 10**9
    assert sim.confirm_garbage_ige(1, frame=110)
    # confirm 後 +garbagespeed（20 幀）才可 tank
    assert sim._garbage_queue[0][0] == 130
    # 沒有 confirm 的永遠不 tank，但仍可被消行取消
    sim2 = make_sim()
    sim2.pieces_placed = 20  # 避開 opener phase 取消加倍
    sim2.receive_garbage_ige(4, frame=100, iid=1, ackiid=0)
    send, cancelled = sim2._cancel_segment(4)
    assert (send, cancelled) == (0, 4)


def test_passthrough_netting_uses_ackiid():
    sim = make_sim()
    sim._record_outgoing(6)  # iid 1
    sim._record_outgoing(1)  # iid 2
    # ackiid=1：iid1 已 ack 不抵銷，iid2 未 ack 抵銷 1 行
    sim.receive_garbage_ige(6, frame=100, iid=5, ackiid=1)
    assert sim._garbage_queue[0][1] == 5
    # 全部被未 ack 攻擊抵銷時不進佇列
    sim2 = make_sim()
    sim2._record_outgoing(6)
    sim2.receive_garbage_ige(6, frame=100, iid=5, ackiid=0)
    assert sim2._garbage_queue == []


def test_league_replay_defaults_from_options():
    replay = Replay(
        replay_id="league-test",
        gamemode="league",
        username="a",
        seed=7,
        handling={"das": 5.1, "arr": 0, "dcd": 0, "sdf": 41, "may20g": False},
        options={
            "seed": 7,
            "gincrease": 0.0035,
            "gmargin": 7200,
            "garbagemargin": 10800,
            "garbageincrease": 0.008,
            "openerphase": 14,
            "spinbonuses": "all-mini+",
            "allclear_garbage": 5,
            "allclear_b2b": 1,
            "b2bcharge_base": 3,
        },
        frames=10,
        events=[],
        results={"stats": {"piecesplaced": 0, "lines": 0}},
    )
    sim = build_sim_from_replay(replay)
    cfg = sim.config
    assert cfg.garbage_mode == "league"
    assert cfg.garbage_netting is True
    assert cfg.tetrio_spawn is True
    assert cfg.clutch is True
    assert cfg.may20g is False
    assert cfg.roundmode == "down"
    # League messiness 預設：change on attack（同攻擊同洞、換攻擊換洞）
    assert cfg.messiness_change == 1.0
    assert cfg.messiness_inner == 0.0
    assert cfg.gravity_margin_frames == 7200
    assert cfg.garbage_margin_frames == 10800
    assert cfg.allclear_garbage == 5
    assert cfg.b2b_charge_base == 4


def test_tetrio_spawn_height_and_may20g():
    # tetrio_spawn：出生高一格（O 高兩格），重力相位差 0.04 格
    sim = make_sim()
    row, _ = sim._spawn_row_col("T")
    row_o, _ = sim._spawn_row_col("O")
    plain = HumanSimulator(HumanConfig(seed=1), seed=1)
    plain_row, _ = plain._spawn_row_col("T")
    plain_row_o, _ = plain._spawn_row_col("O")
    assert row == plain_row - 1
    assert row_o == plain_row_o - 2
    # may20g=False：SDF41 軟降按住時移動不 slam 到底
    sim2 = make_sim(sdf=41.0, may20g=False)
    sim2.piece = Piece("T", 0, 17, 3)
    sim2._held = {"soft_drop"}
    assert sim2._is_20g() is False
    sim3 = make_sim(sdf=41.0, may20g=True)
    sim3._held = {"soft_drop"}
    assert sim3._is_20g() is True


def test_spin_cleared_by_fall():
    # 空中旋轉後硬降進洞不算 spin：下落清除 last_action_rotate
    sim = make_sim()
    sim.piece = Piece("T", 1, 17, 3)
    sim._last_action_rotate = True
    sim.step_events([(0.0, "keydown", "hard_drop", False)])
    assert sim._spin_kind == "none"
    assert sim._last_action_rotate is False


def test_ige_event_order_within_frame():
    # 同幀 IGE 依事件順序執行：hardDrop 鎖定後到的 IGE 先跟
    # 剛送出的攻擊 netting，而不是被該次消行取消。
    sim = make_sim()
    order = []
    sim.step_events(
        [
            (0.4, "keydown", "hard_drop", False),
            (0.4, "ige", "garbage", False, lambda s: order.append(s.pieces_placed)),
        ]
    )
    assert order == [1]  # IGE 在鎖定（pieces=1）之後執行
