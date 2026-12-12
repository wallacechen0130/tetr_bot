"""「原版手感」獎勵（ORIGINAL_REWARD）測試。

數值定義見 envs/reward.py 與 configs/reward_original.yaml：
死亡 -10；消 1 行 0、2 行 +1、3 行 +2、4 行 +4；
Combo 每多一級 +0.5；B2B 困難消除額外 +2；Perfect Clear +4；
T-Spin 2/4/6、mini 0；其餘 shaping 全部歸零。
"""

from __future__ import annotations

import pytest

from envs.config import load_yaml
from envs.engine.events import StepEvents
from envs.engine.rules import ClearType, load_ruleset
from envs.engine.simulator import GameConfig, TetrisSimulator
from envs.reward import ORIGINAL_REWARD, RewardCalculator


def make_snapshot():
    sim = TetrisSimulator(GameConfig(rules=load_ruleset(), target_lines=None, time_limit=None), seed=0)
    return sim.snapshot()


def test_original_config_matches_yaml() -> None:
    yaml_config = load_yaml("configs/reward_original.yaml")
    for key, value in ORIGINAL_REWARD.items():
        assert key in yaml_config, f"reward_original.yaml 缺少 {key}"
        assert yaml_config[key] == value, f"{key}：yaml {yaml_config[key]} != 程式 {value}"


def test_original_line_clear_values() -> None:
    calculator = RewardCalculator(dict(ORIGINAL_REWARD))
    snapshot = make_snapshot()
    cases = [
        (ClearType.SINGLE, 1, 0.0),
        (ClearType.DOUBLE, 2, 1.0),
        (ClearType.TRIPLE, 3, 2.0),
        (ClearType.TETRIS, 4, 4.0),
    ]
    for clear_type, lines, expected in cases:
        events = StepEvents(clear_type=clear_type, lines_cleared=lines, combo=1)
        _total, components = calculator.compute(events, snapshot, snapshot)
        assert components["line_clear"] == expected, clear_type


def test_original_top_out_is_minus_10() -> None:
    calculator = RewardCalculator(dict(ORIGINAL_REWARD))
    snapshot = make_snapshot()
    events = StepEvents(top_out=True)
    _total, components = calculator.compute(events, snapshot, snapshot)
    assert components["top_out"] == -10.0


def test_original_combo_and_b2b() -> None:
    calculator = RewardCalculator(dict(ORIGINAL_REWARD))
    snapshot = make_snapshot()
    # Combo 3：(3-1) * 0.5 = 1.0；B2B Tetris：line_clear 4 + 固定 2。
    events = StepEvents(
        clear_type=ClearType.TETRIS,
        lines_cleared=4,
        combo=3,
        b2b_chain=2,
        b2b_active=True,
        attack_sent=4,
    )
    _total, components = calculator.compute(events, snapshot, snapshot)
    assert components["combo"] == pytest.approx(1.0)
    assert components["b2b"] == pytest.approx(2.0)
    assert components["line_clear"] == 4.0


def test_original_no_shaping() -> None:
    calculator = RewardCalculator(dict(ORIGINAL_REWARD))
    snapshot = make_snapshot()
    # 沒有消行時，除了存活分（0）外所有 shaping 都該是 0。
    events = StepEvents(clear_type=ClearType.NONE, lines_cleared=0, combo=0, holes_created=3, garbage_applied=2)
    _total, components = calculator.compute(events, snapshot, snapshot)
    assert components["survival"] == 0.0
    assert components["new_hole"] == 0.0
    assert components["garbage_received"] == 0.0
    assert components["hole_state"] == 0.0


def test_original_tspin_values() -> None:
    calculator = RewardCalculator(dict(ORIGINAL_REWARD))
    snapshot = make_snapshot()
    for clear_type, expected in (
        (ClearType.TSPIN_SINGLE, 2.0),
        (ClearType.TSPIN_DOUBLE, 4.0),
        (ClearType.TSPIN_TRIPLE, 6.0),
        (ClearType.TSPIN_MINI, 0.0),
    ):
        events = StepEvents(clear_type=clear_type, lines_cleared=1, combo=1)
        _total, components = calculator.compute(events, snapshot, snapshot)
        assert components["line_clear"] == expected, clear_type
