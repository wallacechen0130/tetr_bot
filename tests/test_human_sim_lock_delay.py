"""回歸測試：貼地後的鎖定延遲不能被「一直按旋轉」無限拖延。

背景：MaskablePPO_13 曾學到「按住 rotate_cw」讓方塊永遠不 lock（reset 次數
用完了也一樣），因為離地時 `_lock_timer` 會被重設回滿。TETR.IO 的語意是
貼地起算、reset 次數有限、reset 用完就鎖，這幾條要在這裡固定住。
"""

from __future__ import annotations

from envs.engine.human_sim import HUMAN_ACTION_INDEX, HumanConfig, HumanSimulator

ROTATE = HUMAN_ACTION_INDEX["rotate_cw"]
NOOP = HUMAN_ACTION_INDEX["noop"]


def make_sim() -> HumanSimulator:
    sim = HumanSimulator(HumanConfig(seed=0, mode="versus", replay_garbage=True), seed=0)
    sim.reset(seed=0)
    return sim


def test_holding_rotate_still_locks_pieces() -> None:
    """一直按旋轉也必須鎖定：兩秒內至少要放下一個方塊。"""

    sim = make_sim()
    for _ in range(120):
        sim.step_frame(ROTATE)
    assert sim.snapshot().pieces_placed >= 1
    assert not sim.snapshot().top_out


def test_holding_rotate_does_not_stall_forever() -> None:
    """曾經的 bug：2,400 幀只按旋轉 → pieces_placed == 0。"""

    sim = make_sim()
    for _ in range(2400):
        sim.step_frame(ROTATE)
        if sim.snapshot().top_out:
            break
    assert sim.snapshot().pieces_placed >= 5


def test_lock_delay_never_resets_while_airborne_after_touching_ground() -> None:
    """貼過地之後，計時器只會遞減；reset 用滿後會被強制鎖定。"""

    sim = make_sim()
    for _ in range(600):
        sim.step_frame(ROTATE)
        if sim.snapshot().pieces_placed >= 1:
            break
    assert sim.snapshot().pieces_placed >= 1
    # 鎖定下一顆時 reset 與計時器都歸零重來
    assert sim._lock_resets == 0
    assert sim._lock_grounded is False


def test_noop_still_locks_normally() -> None:
    sim = make_sim()
    for _ in range(400):
        sim.step_frame(NOOP)
        if sim.snapshot().pieces_placed >= 3:
            break
    assert sim.snapshot().pieces_placed >= 3


def test_reset_count_is_capped() -> None:
    """reset 次數不會超過 lock_delay_max_resets。"""

    sim = make_sim()
    cap = sim.config.lock_delay_max_resets
    for _ in range(1200):
        sim.step_frame(ROTATE)
        assert sim._lock_resets <= cap
        if sim.snapshot().pieces_placed >= 2:
            break
    assert sim.snapshot().pieces_placed >= 2
