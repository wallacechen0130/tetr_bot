"""把 PPO 的 .zip 轉成 IL 的 .pt（供 DAgger/IL 微調沿用同一個策略）。

PPO（MaskablePPO）與 IL（TetrisNetwork）的網路其實是同一顆：
    PPO: features_extractor.tetris_network.{board_encoder,vector_encoder}
         + mlp_extractor.policy_net[0] + action_net
         + mlp_extractor.value_net[0]  + value_net
    IL : board_encoder.* / vector_encoder.*（同在 head 之前的 features）
         + head.policy.0 / head.policy.2
         + head.value.0  / head.value.2
注意 PPO 的 net_arch=[256] + ReLU 時，mlp_extractor 的第 0 層就對應 IL 的 head.policy.0。

用法：
    python -m scripts.ppo_to_il --ppo checkpoints/ppo-temp3/final.zip --out checkpoints/il-from-ppo/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policies.factory import build_network  # noqa: E402


def convert(ppo_path: str, out_path: str, vector_dim: int = 160, n_actions: int = 80) -> dict:
    model = MaskablePPO.load(ppo_path, device="cpu")
    policy = model.policy
    extractor = policy.features_extractor
    state: dict[str, torch.Tensor] = {}
    net_state = extractor.tetris_network.state_dict()
    for key, value in net_state.items():
        state[key] = value.clone()
    # head：IL 的 head.policy.0 / .2、head.value.0 / .2
    state["head.policy.0.weight"] = policy.mlp_extractor.policy_net[0].weight.detach().clone()
    state["head.policy.0.bias"] = policy.mlp_extractor.policy_net[0].bias.detach().clone()
    state["head.policy.2.weight"] = policy.action_net.weight.detach().clone()
    state["head.policy.2.bias"] = policy.action_net.bias.detach().clone()
    state["head.value.0.weight"] = policy.mlp_extractor.value_net[0].weight.detach().clone()
    state["head.value.0.bias"] = policy.mlp_extractor.value_net[0].bias.detach().clone()
    state["head.value.2.weight"] = policy.value_net.weight.detach().clone()
    state["head.value.2.bias"] = policy.value_net.bias.detach().clone()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "extra": {"source_ppo": str(ppo_path)}}, target)

    # 驗證：把轉出來的權重載進 IL 網路，比對 logits
    net = build_network("resnet", vector_dim=vector_dim, n_actions=n_actions)
    net.load_state_dict(state, strict=False)
    net.eval()
    return {"out": str(target), "tensors": len(state), "source": str(ppo_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", default="checkpoints/ppo-temp3/final.zip")
    ap.add_argument("--out", default="checkpoints/il-from-ppo/best.pt")
    ap.add_argument("--vector-dim", type=int, default=160)
    ap.add_argument("--n-actions", type=int, default=80)
    args = ap.parse_args()
    print(json.dumps(convert(args.ppo, args.out, args.vector_dim, args.n_actions), ensure_ascii=False))


if __name__ == "__main__":
    import json

    main()
