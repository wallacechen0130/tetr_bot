"""Phase 4：模仿學習訓練（Board → Action）。"""

from __future__ import annotations

import argparse
import json

from envs.config import load_yaml
from trainers.common import write_json
from trainers.il_trainer import ILConfig, ILTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="模仿學習訓練")
    parser.add_argument("--config", default="configs/il.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="只用前 N 筆樣本（除錯用）")
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--network", default=None, choices=["small_cnn", "cnn", "resnet", "cnn_attention", "transformer"])
    parser.add_argument("--out", default="logs/il_result.json")
    parser.add_argument("--init-model", default=None, help="從現有 .pt 權重微調（而不是從頭訓練）")
    args = parser.parse_args()

    config = ILConfig.from_dict(load_yaml(args.config))
    if args.data_root:
        config.data_root = args.data_root
    if args.checkpoint_dir:
        config.checkpoint_dir = args.checkpoint_dir
    if args.network:
        config.network = args.network
    config.limit = args.limit

    trainer = ILTrainer(config, device=args.device)
    if args.init_model:
        from pathlib import Path

        from trainers.common import load_checkpoint

        if Path(args.init_model).is_file():
            load_checkpoint(args.init_model, trainer.model, map_location=trainer.device)
            print(f"[train_il] 從 {args.init_model} 微調（不是從頭訓練）")
    result = trainer.fit(epochs=args.epochs)
    write_json(args.out, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
