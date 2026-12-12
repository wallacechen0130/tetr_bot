"""自我對戰（self-play）聯賽測試。"""

from __future__ import annotations

from pathlib import Path

from scripts.selfplay import League, PoolEntry, VersusMatch, elo_expected, elo_update, load_agent


def test_elo_math() -> None:
    assert elo_expected(1500, 1500) == 0.5
    assert elo_expected(1600, 1400) > 0.5
    assert elo_update(1500, 1500, 1.0) > 1500
    assert elo_update(1500, 1500, 0.0) < 1500
    assert elo_update(1500, 1500, 0.5) == 1500


def test_versus_match_completes() -> None:
    challenger = load_agent("heuristic")
    champion = load_agent("heuristic")
    match = VersusMatch(seed=0, max_pieces=20, piece_time=0.5)
    result = match.play(challenger, champion, seed=0)
    assert result.winner in ("challenger", "champion", None)
    assert result.challenger_pieces > 0
    assert result.champion_pieces > 0


def test_league_promotion_and_pool_cap() -> None:
    league = League(pool_dir=Path("/tmp/sp-test-pool"))
    for i in range(7):
        league.add_champion(PoolEntry(name=f"m{i}", path=f"m{i}.zip", elo=1500 + i))
    assert len(league.entries) == 5  # 池子上限 5
    assert league.champion is not None
    assert league.champion.name == "m6"  # 最後加入的是冠軍
    assert league.entries[0].elo >= league.entries[-1].elo


def test_league_bootstrap_heuristic_and_pool_specs(tmp_path) -> None:
    league = League.load(tmp_path / "pool")
    assert league.pool_specs() == ["heuristic"]  # 空池 bootstrap 教師
    entry = league.bootstrap_heuristic()
    assert entry.path == "heuristic"
    assert league.champion is not None and league.champion.name == "heuristic"
    # 重載後池子還在（pool.json 持久化）
    assert League.load(tmp_path / "pool").pool_specs() == ["heuristic"]


def test_human_versus_match_heuristic_beats_hard_drop() -> None:
    from scripts.selfplay import HumanVersusMatch

    match = HumanVersusMatch("heuristic", "hard_drop", seed=0, max_pieces=60)
    result = match.play(seed=0)
    assert result.winner == "challenger"  # hard_drop 對手先 top out
    assert result.challenger_pieces > 0
    assert result.frames > 0


def test_human_versus_env_pool_sampling_and_garbage_exchange() -> None:
    import gymnasium as gym

    import envs  # noqa: F401 - 匯入即註冊環境
    from envs.engine.human_sim import HUMAN_ACTION_INDEX

    env = gym.make(
        "TetrisHumanVersus-v0",
        seed=0,
        opponent_pool=["hard_drop", "noop", "random"],
        max_frames=600,
    )
    specs = {env.reset()[1]["opponent_spec"] for _ in range(12)}
    assert len(specs) >= 2  # 每局從池子隨機抽，不是固定對手

    # 垃圾交換：把攻擊送進學習者 pending，觀測要看得到 pending 量，
    # 且消行取消/tank 結算走 replay_garbage 路徑不報錯。
    env2 = gym.make(
        "TetrisHumanVersus-v0", seed=1, opponent_pool=["noop"], max_frames=3600
    )
    env2.reset(seed=1)
    env2.unwrapped.sim.receive_garbage_ige(4)
    obs, _reward, _term, _trunc, info = env2.step(HUMAN_ACTION_INDEX["noop"])
    assert obs["garbage"][0] > 0  # pending 4 行有反映在觀測
    assert info["opponent_spec"] == "noop"
    env.close()
    env2.close()


def test_run_league_human_promotion(tmp_path) -> None:
    from scripts.selfplay import run_league

    summary = run_league(
        "heuristic",
        champion_spec="hard_drop",
        games=2,
        pool_dir=str(tmp_path / "pool"),
        seed=0,
        max_pieces=60,
        human=True,
    )
    assert summary["human"] is True
    assert summary["wins"] == 2
    assert summary["promoted"] is True
    assert summary["pool"][0]["name"] == "heuristic"
    assert summary["challenger_elo"] > 1500
