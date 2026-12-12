"""Zenith 垃圾規則單元測試（公開規則，見 docs/14_replay_il.md §14.6）。"""

from envs.engine.human_sim import HumanConfig, HumanSimulator
from envs.engine.rules import classify_clear


def make_sim(**kwargs) -> HumanSimulator:
    cfg = HumanConfig(seed=12345, replay_garbage=True, **kwargs)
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


def test_zenith_single_sends_one_at_zero_combo():
    sim = make_sim()
    assert segments(sim, 1) == [1]
    # combo 中 Single 基礎 0，倍率後仍 0（combo=1 時 ln 規則不啟動）
    assert segments(sim, 1, prev_combo=1) == []


def test_base_attack_table_and_mini_spin():
    sim = make_sim()
    assert segments(sim, 2) == [1]
    assert segments(sim, 3) == [2]
    assert segments(sim, 4) == [4]
    # Mini spin 不加成、同一般消行；完整 spin 2/4/6
    assert segments(sim, 1, spin="mini") == []
    assert segments(sim, 2, spin="mini") == [1]
    assert segments(sim, 3, spin="mini") == [2]
    assert segments(sim, 1, spin="full") == [2]
    assert segments(sim, 2, spin="full") == [4]
    assert segments(sim, 3, spin="full") == [6]


def test_b2b_charging_adds_one():
    sim = make_sim()
    assert segments(sim, 4, prev_b2b=1) == [5]
    assert segments(sim, 4, prev_b2b=0) == [4]


def test_surge_release_three_segments():
    sim = make_sim()
    # streak 8 -> Surge 5（QP 起始 1、每級 +1），分三段在一般段之前
    segs = segments(sim, 1, prev_b2b=8)
    assert segs[:3] == [2, 2, 1]
    assert sum(segs[:3]) == 5
    # streak 4 -> Surge 1
    segs = segments(sim, 2, prev_b2b=4)
    assert sum(segs[:-1]) == 1
    # streak <4 不釋放
    assert segments(sim, 2, prev_b2b=3) == [1]


def test_combo_multiplier_and_log_case():
    sim = make_sim(roundmode="down")
    # Double base1, combo2: 1*(1+0.5)=1.5 -> down=1；ln 規則 max(ln(3.5)=1.25)
    assert segments(sim, 2, prev_combo=2) == [1]
    # Single base0, combo4: ln(1+5)=1.79 -> down=1
    assert segments(sim, 1, prev_combo=4) == [1]
    # Quad combo4: 4*2=8
    assert segments(sim, 4, prev_combo=4) == [8]


def test_allclear_segment_and_special_bonus():
    sim = make_sim()
    # All Clear 獨立段 +3
    assert segments(sim, 4, pc=True) == [4, 3]
    # quad 消到垃圾 +1 special bonus
    assert segments(sim, 4, garbage_cleared=2) == [5]
    # 一般 Double 消垃圾不加
    assert segments(sim, 2, garbage_cleared=1) == [1]


def test_windup_segmentation():
    sim = make_sim(garbage_amount_multiplier=1.0)
    sim.receive_garbage_ige(9, frame=1000)
    amounts = [item[1] for item in sim._garbage_queue]
    ready = [item[0] for item in sim._garbage_queue]
    assert amounts == [4, 4, 1]
    assert ready == [1060, 1090, 1120]  # 1 秒後開始、段間 0.5 秒
    # 同時只能一個 windup：下一個排在後面
    sim.receive_garbage_ige(8, frame=1010)
    amounts = [item[1] for item in sim._garbage_queue]
    assert amounts == [4, 4, 1, 4, 4]
    assert sim._garbage_queue[3][0] >= 1120


def test_volatile_multipliers():
    sim = make_sim(receive_multiplier=2.0, cancel_multiplier=2.0)
    sim.receive_garbage_ige(2, frame=0)
    assert sim.garbage_received == 4
    assert segments(sim, 4) == [8]


def test_opener_phase_double_cancel():
    sim = make_sim()
    sim.receive_garbage_ige(4, frame=0)
    # 前 14 顆、pending>=sent 時取消加倍：攻擊 2 取消 4
    send, cancelled = sim._cancel_segment(2)
    assert (send, cancelled) == (0, 4)
    # 超過 opener phase 後不再加倍
    sim2 = make_sim()
    sim2.pieces_placed = 20
    sim2.receive_garbage_ige(4, frame=0)
    send, cancelled = sim2._cancel_segment(2)
    assert (send, cancelled) == (0, 2)


def test_grace_delay_by_floor():
    sim = make_sim(
        zenith_grace_seconds=(0, 3.8, 3.0, 2.3, 1.7, 1.2, 0.8, 0.5, 0.5, 0.5, 0.2),
        floor_split_frames=(600, 1200),
    )
    assert sim._garbage_delay_frames(0) == round(3.8 * 60)
    assert sim._garbage_delay_frames(600) == round(3.0 * 60)
    assert sim._garbage_delay_frames(1200) == round(2.3 * 60)
