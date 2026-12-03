"""Run the real ``finetune.train()`` on a CPU synthetic fixture.

Used for the controlled experiments in docs/CLAUDE_DEBUG_REPORT.md. The fixture
and tiny model come from ``python -m codeswitch_asr.ctc_debug make-synthetic``.
Synthetic results validate the code path only; they do not predict XLS-R speed.

Example:
    uv run python scripts/train_on_synthetic_fixture.py \
        configs/ft_cs_dialogue_overfit.yaml /tmp/fx/root /tmp/fx/tiny /tmp/runs/train8 \
        '{"epochs": 300, "optimizer": {"lr": 1e-3}, "checkpoint_save_interval_epochs": 1000}' 8

Arguments: CONFIG ROOT MODEL_DIR OUTPUT_DIR [JSON_OVERRIDES] [MAX_TRAIN_SAMPLES]
"""

import json
import sys
from pathlib import Path

from codeswitch_asr import finetune
from codeswitch_asr.ctc_debug import synthetic_split_counts


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    cfg_path, root, model_dir, out = sys.argv[1:5]
    overrides = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    max_train_samples = int(sys.argv[6]) if len(sys.argv) > 6 else None
    config = finetune.load_yaml_config(cfg_path)
    config.update({
        "base_model": model_dir,
        "output_dir": out,
        "_disable_wandb": True,
        "data_config": str(Path(__file__).parents[1] / "configs" / "data.yaml"),
    })
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key].update(value)
        else:
            config[key] = value
    with synthetic_split_counts(Path(root)):
        result = finetune.train(
            config, dataset_root=root, device_selection="cpu",
            max_train_samples=max_train_samples,
        )
    print("RESULT", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
