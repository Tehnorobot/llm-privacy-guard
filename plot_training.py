"""Recreate run-local training figures from progress.jsonl and history.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

BLUE = "#2166ac"
ORANGE = "#c46b25"
GREEN = "#187a65"
GRAY = "#646b72"


def plot_training(run_dir, formats=("png",)):
    """Write reusable static plots under run_dir/plots; never change run metrics."""
    run_dir = Path(run_dir)
    with (run_dir / "progress.jsonl").open(encoding="utf-8") as stream:
        progress = [json.loads(line) for line in stream if line.strip()]
    training = [row for row in progress if row["event"] == "training"]
    if not training:
        raise ValueError(f"No training steps in {run_dir}")
    history_path = run_dir / "history.json"
    history = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if history_path.exists()
        else []
    )
    history = sorted(history, key=lambda row: row["epoch"])
    best_path = run_dir / "best.json"
    best = (
        json.loads(best_path.read_text(encoding="utf-8"))
        if best_path.exists()
        else None
    )
    config_path = run_dir / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
    )
    dataset = Path(config["data"]).name if "data" in config else run_dir.parent.name
    name = f"{dataset} · {run_dir.name}"
    epochs = [row["epoch"] for row in history]
    output = run_dir / "plots"
    output.mkdir(exist_ok=True)
    paths = []

    def finish(fig, filename):
        for fmt in formats:
            path = output / f"{filename}.{fmt}"
            fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
            paths.append(path)
        plt.close(fig)

    def style(ax, ylabel, xlabel):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)
        ax.set_axisbelow(True)

    def mark_best(ax):
        if best is not None and best["epoch"] in epochs:
            ax.axvline(
                best["epoch"],
                color=GRAY,
                linestyle="--",
                linewidth=1.2,
                label=f"Best checkpoint: epoch {best['epoch']}",
            )

    def epoch_axis(ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    with plt.rc_context(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "figure.titlesize": 16,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
        }
    ):
        fig, axes = plt.subplots(
            2 if history else 1,
            1,
            figsize=(10, 7 if history else 4),
            layout="constrained",
            squeeze=False,
        )
        step_ax = axes[0, 0]
        fig.suptitle(f"{name} — training loss", fontweight="bold")
        # loss in progress.jsonl is the cumulative within-epoch token mean,
        # not instantaneous batch loss. Never connect across epoch resets.
        for epoch in sorted({row["epoch"] for row in training}):
            part = [r for r in training if r["epoch"] == epoch]
            step_ax.plot(
                [r["step"] for r in part],
                [r["loss"] for r in part],
                color=BLUE,
                marker=".",
                markersize=3,
                linewidth=1.3,
            )
            if epoch > training[0]["epoch"]:
                step_ax.axvline(part[0]["step"], color=GRAY, alpha=0.22, linewidth=0.8)
        step_ax.set_title("Running mean within each epoch", loc="left")
        if all(r["loss"] > 0 for r in training):
            step_ax.set_yscale("log")
            style(step_ax, "Loss (log scale)", "Optimizer update")
        else:
            style(step_ax, "Loss", "Optimizer update")
        if history:
            ax = axes[1, 0]
            loss = [r["training_loss"] for r in history]
            ax.plot(epochs, loss, color=BLUE, marker="o", markersize=5)
            if all(x > 0 for x in loss):
                ax.set_yscale("log")
                style(ax, "Loss (log scale)", "Epoch")
            else:
                style(ax, "Loss", "Epoch")
            ax.set_title("Full-epoch mean training loss", loc="left")
            epoch_axis(ax)
            mark_best(ax)
            if best is not None and best["epoch"] in epochs:
                ax.legend(loc="upper right", frameon=False)
        finish(fig, "training_loss")

        if history:
            fig, axes = plt.subplots(
                2, 1, figsize=(10, 7.5), sharex=True, layout="constrained"
            )
            fig.suptitle(f"{name} — validation quality", fontweight="bold")
            for ax, title, key in zip(
                axes,
                ("Exact typed entities", "Character masking"),
                ("strict_span_micro", "char_mask"),
            ):
                for metric, color, marker in (
                    ("precision", BLUE, "s"),
                    ("recall", ORANGE, "^"),
                    ("f1", GREEN, "o"),
                ):
                    values = [r["validation"][key][metric] for r in history]
                    ax.plot(
                        epochs,
                        values,
                        marker=marker,
                        markersize=5,
                        color=color,
                        label=metric.capitalize(),
                        linewidth=2 if metric == "f1" else 1.4,
                    )
                ax.set_title(title, loc="left")
                style(ax, "Score", "Epoch")
                ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
                ax.set_ylim(top=1.0)
                epoch_axis(ax)
                mark_best(ax)
                ax.legend(loc="lower right", ncol=2, frameon=False)
            axes[0].set_xlabel("")
            finish(fig, "validation_metrics")

        if all("lr" in row for row in training):
            fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
            fig.suptitle(f"{name} — learning rate", fontweight="bold")
            ax.plot(
                [row["step"] for row in training],
                [row["lr"] for row in training],
                color=BLUE,
                linewidth=1.7,
            )
            ax.set_ylim(bottom=0)
            style(ax, "Learning rate", "Optimizer update")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            finish(fig, "learning_rate")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "svg", "pdf"), default=["png"]
    )
    args = parser.parse_args()
    for path in plot_training(args.run_dir, args.formats):
        print(path)
