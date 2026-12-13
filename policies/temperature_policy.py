"""帶「取樣溫度」的 MaskableActorCriticPolicy。

為什麼需要：IL/BC 訓練出來的策略通常很軟（max softmax 0.3–0.5）。
PPO 的 rollout 是**取樣**動作，軟策略取樣時等於亂玩（實測 argmax 172 顆、
取樣 15 顆），於是 PPO 從一個實際很爛的起點開始學，最後塌成「早點死」。

作法：在 `_get_action_dist_from_latent()` 把 logits 除以 temperature
（τ<1 = 更果斷）。因為 forward()（rollout 取樣 + log_prob）與
evaluate_actions()（PPO 更新時的 log_prob）都走同一個方法，
**取樣與 logprob 一定用同一套溫度**，importance ratio 不會歪。

溫度排程（TemperatureScheduleCallback）：τ 從 start 線性退火到 end，
避免一路 τ=0.3 變成「複讀 BC」——後段恢復探索，PPO 才有機會超越教師。
"""

from __future__ import annotations

from typing import Any

import torch as th
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback


class TemperatureMaskablePolicy(MaskableActorCriticPolicy):
    """logits 先除以 temperature 再建分佈（取樣與 logprob 共用）。"""

    temperature: float = 1.0

    def train(self, mode: bool = True):  # type: ignore[override]
        """刻意讓 BatchNorm 永遠維持 eval（用 running stats）。

        board encoder 內含 BatchNorm2d。PPO 在 rollout 時一個 batch 只有
        n_envs 筆、更新時是 batch_size 筆，若 BN 用 batch 統計，同一筆觀測
        算出的 logits 會不一樣 → old_log_prob 與更新時重算的 log_prob 對不上，
        importance ratio 直接歪掉（實測 lr=1e-7 幾乎不更新時 approx_kl 仍
        高達 3.0，策略照樣崩）。凍結 BN 後兩邊一致。
        """

        super().train(mode)
        for module in self.modules():
            if isinstance(module, th.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):  # type: ignore[override]
        action_logits = self.action_net(latent_pi)
        tau = float(getattr(self, "temperature", 1.0))
        if tau != 1.0 and tau > 0:
            action_logits = action_logits / tau
        return self.action_dist.proba_distribution(action_logits=action_logits)

    def set_temperature(self, tau: float) -> None:
        self.temperature = float(max(tau, 1e-3))


class TemperatureScheduleCallback(BaseCallback):
    """依訓練進度把 policy 的取樣溫度從 start 線性退火到 end。"""

    def __init__(self, start: float = 0.3, end: float = 1.0, total_timesteps: int = 300_000,
                 hold_fraction: float = 0.2, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.start = float(start)
        self.end = float(end)
        self.total = max(1, int(total_timesteps))
        self.hold = float(hold_fraction)

    def _tau(self, steps: int) -> float:
        hold_steps = int(self.total * self.hold)
        if steps <= hold_steps:
            return self.start
        progress = min(1.0, (steps - hold_steps) / max(1, self.total - hold_steps))
        return self.start + (self.end - self.start) * progress

    def _on_rollout_start(self) -> None:
        # 必須在「rollout 開始」時改溫度，不能在 _on_step 改：
        # 一次 rollout 的 log_prob 是用當時的 τ 算的，PPO 更新時會用同一個 τ
        # 重算；若 τ 在 rollout 中途變動，importance ratio 會整批歪掉
        # （實測：ep_len 173 → 24 → 10 直接塌掉）。
        policy = self.model.policy
        if hasattr(policy, "set_temperature"):
            tau = self._tau(self.num_timesteps)
            policy.set_temperature(tau)
            if self.verbose:
                print(f"[temperature] rollout start steps={self.num_timesteps} tau={tau:.3f}", flush=True)

    def _on_step(self) -> bool:
        return True


def apply_temperature(policy: Any, tau: float) -> None:
    if hasattr(policy, "set_temperature"):
        policy.set_temperature(tau)
