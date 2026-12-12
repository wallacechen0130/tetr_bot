"""人類低階環境（TetrisHuman-v0）測試。"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

import envs  # noqa: F401 - 匯入即註冊環境
from envs.engine.human_sim import HUMAN_ACTION_INDEX
from envs.gym.human_env import N_HUMAN_ACTIONS


def test_human_env_registered_and_shapes() -> None:
    env = gym.make("TetrisHuman-v0", seed=0)
    observation, info = env.reset(seed=0)
    assert env.action_space.n == N_HUMAN_ACTIONS == 9
    assert observation["board"].shape == (2, 20, 10)
    assert observation["action_mask"].shape == (9,)
    # 人類向量維度：piece 7 + hold 8 + hold可用 1 + 佇列 49 + combo/b2b 4
    # + 垃圾 3 + stats 8 + mask 9 = 89
    from envs.gym.obs_encoder import human_vector_from_observation

    assert human_vector_from_observation(observation).shape == (89,)
    assert info["pieces"] == 0
    env.close()


def test_human_env_hard_drop_locks_piece() -> None:
    env = gym.make("TetrisHuman-v0", seed=1)
    env.reset(seed=1)
    observation, reward, terminated, truncated, info = env.step(HUMAN_ACTION_INDEX["hard_drop"])
    assert info["pieces"] == 1
    assert not terminated
    env.close()


def test_human_env_hold_masks_after_use() -> None:
    env = gym.make("TetrisHuman-v0", seed=2)
    env.reset(seed=2)
    hold = HUMAN_ACTION_INDEX["hold"]
    assert env.unwrapped.action_masks()[hold]
    env.step(hold)
    assert not env.unwrapped.action_masks()[hold]
    env.close()


def test_human_env_falling_piece_visible_in_board() -> None:
    env = gym.make("TetrisHuman-v0", seed=3)
    observation, _ = env.reset(seed=3)
    # 方塊在出生時大多還在 buffer（可見區上方），所以可見區的格數
    # 不一定是 4；正確的檢查是：board channel 0 等於
    # board_with_piece() 的可見部分，且完整棋盤上有 4 格方塊。
    sim = env.unwrapped.sim
    grid = sim.board_with_piece()
    assert int((grid != 0).sum()) == 4
    visible = grid[grid.shape[0] - 20 :]
    assert np.array_equal(observation["board"][0], (visible != 0).astype(np.float32))
    env.close()


def test_human_env_random_play_terminates() -> None:
    env = gym.make("TetrisHuman-v0", seed=4, max_frames=600)
    env.reset(seed=4)
    rng = np.random.default_rng(0)
    done = False
    steps = 0
    while not done and steps < 600:
        _obs, _rew, terminated, truncated, _info = env.step(int(rng.integers(0, 9)))
        done = bool(terminated or truncated)
        steps += 1
    assert done
    env.close()


def test_human_env_reward_uses_original_preset() -> None:
    """人類環境預設用原版手感獎勵：消 1 行 0 分、死掉 -10。"""

    from envs.reward import ORIGINAL_REWARD

    env = gym.make("TetrisHuman-v0", seed=5)
    assert env.unwrapped.reward.config["top_out"] == ORIGINAL_REWARD["top_out"] == -10.0
    assert env.unwrapped.reward.config["single"] == 0.0
    assert env.unwrapped.reward.config["tetris"] == 4.0
    env.close()
