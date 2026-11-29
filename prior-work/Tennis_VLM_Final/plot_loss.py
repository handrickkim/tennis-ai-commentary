"""Plot the recorded training and validation losses."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=ROOT / "results/full_training.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/loss.png")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["status"] != "completed":
        raise ValueError("Plot requires a completed run")

    history = report["history"]
    validation = [(row["epoch"], row["val_loss"]) for row in history]
    training = [(row["epoch"], row["train_loss"]) for row in history if "train_loss" in row]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    ax.plot(*zip(*training), marker="o", color="#244670", label="Train")
    ax.plot(*zip(*validation), marker="o", color="#00766a", label="Validation")
    best_epoch, best_loss = report["best_epoch"], report["best_validation_loss"]
    ax.scatter([best_epoch], [best_loss], s=130, facecolors="none", edgecolors="#00766a", zorder=4)
    ax.annotate(f"Selected epoch {best_epoch}  ({best_loss:.3f})", (best_epoch, best_loss),
                xytext=(-16, 29), textcoords="offset points", ha="right", color="#006357",
                arrowprops={"arrowstyle": "-", "color": "#00766a", "shrinkB": 8},
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.set_title("Qwen3-VL-2B QLoRA loss", loc="left", fontsize=16, pad=12)
    ax.set(xlabel="Epoch", ylabel="Token cross-entropy",
           xticks=[epoch for epoch, _ in validation])
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
