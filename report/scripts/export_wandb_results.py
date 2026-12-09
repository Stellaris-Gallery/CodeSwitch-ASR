from pathlib import Path
import csv
import json
import math

import wandb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT = Path(__file__).resolve().parents[1]
EVIDENCE = REPORT / "evidence"
FIGURES = REPORT / "figures"

EVIDENCE.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

PROJECT = "codeswitch-asr/codeswitch-asr"

RUNS = {
    "A": "2mwhcmeh",
    "A-noise": "luk6jqpk",
    "B": "yct4kikf",
}

METRICS = {
    "train/epoch_loss": "Training loss",
    "dev/loss": "Development loss",
    "dev/MER": "Development MER (%)",
}

SUMMARY_KEYS = [
    "best/epoch",
    "best/dev_MER",
    "test/MER",
    "test/MER/CN",
    "test/MER/EN",
    "test/MER/MIX",
    "ours_test/MER",
    "ours_test/MER/CN",
    "ours_test/MER/EN",
    "ours_test/MER/MIX",
    "ours_test_unflagged/MER",
]

api = wandb.Api()

summaries = {}
curves = {}
records = []

for condition, run_id in RUNS.items():
    run = api.run(f"{PROJECT}/{run_id}")

    print(f"\n{'=' * 60}")
    print(f"{condition}: {run.name} ({run_id})")
    print(f"State: {run.state}")

    summary = {
        key: run.summary.get(key)
        for key in SUMMARY_KEYS
    }

    summaries[condition] = {
        "run_id": run_id,
        "metrics": summary,
    }

    for key, value in summary.items():
        if value is None:
            print(f"{key}: MISSING")
        elif "MER" in key:
            print(f"{key}: {100 * value:.4f}%")
        else:
            print(f"{key}: {value}")

    curves[condition] = {}

    for metric in METRICS:
        points = {}

        for row in run.scan_history(
            keys=["epoch", metric]
        ):
            epoch = row.get("epoch")
            value = row.get(metric)

            if epoch is None or value is None:
                continue

            if not math.isfinite(float(value)):
                raise ValueError(
                    f"Non-finite value: {condition}, {metric}"
                )

            if epoch in points and not math.isclose(
                points[epoch], value,
                rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(
                    f"Conflicting history: "
                    f"{condition}, {metric}, epoch {epoch}"
                )

            points[epoch] = value

        curves[condition][metric] = points

        print(f"\n{metric}:")
        for epoch, value in sorted(points.items()):
            print(f"  Epoch {epoch}: {value:.8f}")

            records.append({
                "condition": condition,
                "run_id": run_id,
                "epoch": epoch,
                "metric": metric,
                "value": value,
            })

# Export evidence without modifying W&B runs.

with open(
    EVIDENCE / "wandb_summary.json", "w"
) as f:
    json.dump(
        summaries, f, indent=2, allow_nan=False
    )

with open(
    EVIDENCE / "epoch_metrics.csv",
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "condition", "run_id",
            "epoch", "metric", "value"
        ],
    )
    writer.writeheader()
    writer.writerows(records)

# Require complete five-epoch history.

for condition in RUNS:
    for metric in METRICS:
        epochs = set(curves[condition][metric])

        if epochs != {1, 2, 3, 4, 5}:
            raise ValueError(
                f"Incomplete history: {condition}, "
                f"{metric}, epochs={sorted(epochs)}"
            )

# IEEE-style vector figure.

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
})

styles = {
    "A": {
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-"
    },
    "A-noise": {
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--"
    },
    "B": {
        "color": "#009E73",
        "marker": "^",
        "linestyle": "-."
    },
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(7.0, 2.3),
    layout="constrained"
)

for index, (metric, title) in enumerate(METRICS.items()):
    ax = axes[index]

    for condition in RUNS:
        points = sorted(
            curves[condition][metric].items()
        )

        epochs = [x for x, _ in points]
        values = [y for _, y in points]

        if metric == "dev/MER":
            values = [100 * y for y in values]

        ax.plot(
            epochs, values,
            label=condition,
            linewidth=1.2,
            markersize=3.5,
            **styles[condition]
        )

    ax.set_title(f"({chr(97 + index)}) {title}")
    ax.set_xlabel("Epoch")
    ax.set_xticks(range(1, 6))
    ax.grid(alpha=0.25)

    if index == 0:
        ax.legend(frameon=False)

fig.savefig(
    FIGURES / "training-curves.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("\nExport completed.")
print(EVIDENCE / "wandb_summary.json")
print(EVIDENCE / "epoch_metrics.csv")
print(FIGURES / "training-curves.pdf")