"""Export safe experiment summaries and generate the NER research figures."""

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
DATASETS = ("redmadrobot", "russian_pii_66k", "hard_data")
TITLES = {
    "redmadrobot": "RedMadRobot",
    "russian_pii_66k": "Russian PII 66K",
    "hard_data": "Hard Data",
}
COLORS = {"RuBERT": "#157A84", "XLM-R": "#8055AD"}
FN = "#B6374A"
FP = "#D68922"
INK = "#263247"
GRID = "#DCE3EB"
FORMATS = ("png", "svg")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": GRID,
        "grid.alpha": 0.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    }
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def backbone(row):
    return "RuBERT" if row["model"].startswith("DeepPavlov/") else "XLM-R"


def label(row, include_epochs=True):
    return f"{backbone(row)} · {row['epochs']} ep." if include_epochs else backbone(row)


def key(row):
    return row["dataset"], row["run"]


def zip_exact(*values):
    """Strict zip for the notebook's Python 3.9 plotting environment."""
    if len({len(v) for v in values}) != 1:
        raise ValueError("Figure inputs have different lengths")
    return zip(*values)


def export_results(source, target):
    if target.exists():
        raise FileExistsError(f"Will not overwrite existing results: {target}")
    target.mkdir(parents=True)
    for name in ("summary.csv", "by_type.csv", "selected_models.json"):
        shutil.copy2(source / name, target / name)
    for row in read_csv(source / "summary.csv"):
        old = source / "experiments" / row["dataset"] / row["run"]
        new = target / "experiments" / row["dataset"] / row["run"]
        new.mkdir(parents=True)
        config = load_json(old / "config.json")
        # Portable copies: never modify originals or publish local user paths.
        config["data"] = f"datasets/seed-42/{row['dataset']}"
        config["output"] = f"runs/{row['dataset']}/{row['run']}"
        save_json(new / "config.json", config)
        for name in ("history.json", "best.json", "status.json", "test_metrics.json"):
            shutil.copy2(old / name, new / name)
        # Progress records only contain numeric training telemetry and checkpoint paths.
        with (
            (old / "progress.jsonl").open(encoding="utf-8") as src,
            (new / "progress.jsonl").open("w", encoding="utf-8") as dst,
        ):
            for line in src:
                event = json.loads(line)
                if "path" in event:
                    event["path"] = (
                        f"{config['output']}/checkpoints/{Path(event['path']).name}"
                    )
                dst.write(json.dumps(event, ensure_ascii=False) + "\n")
        (new / "masking_audit").mkdir()
        for name in ("report.json", "manifest.json"):
            shutil.copy2(old / "masking_audit" / name, new / "masking_audit" / name)
        (new / "inference_benchmark").mkdir()
        shutil.copy2(
            old / "inference_benchmark" / "benchmark.json",
            new / "inference_benchmark" / "benchmark.json",
        )


class Figures:
    def __init__(self, source, output):
        self.source = source
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.rows = sorted(
            read_csv(source / "summary.csv"),
            key=lambda r: (
                DATASETS.index(r["dataset"]),
                backbone(r) != "RuBERT",
                int(r["epochs"]),
            ),
        )
        self.classes = read_csv(source / "by_type.csv")
        self.selected = {key(r) for r in load_json(source / "selected_models.json")}
        self.gallery = []

    def group(self, dataset, selected=False):
        return [
            row
            for row in self.rows
            if row["dataset"] == dataset and (not selected or key(row) in self.selected)
        ]

    def run_file(self, row, name):
        return self.source / "experiments" / row["dataset"] / row["run"] / name

    def save(self, fig, name, title, caption):
        fig.suptitle(
            title, x=0.05, ha="left", fontsize=17, fontweight="bold", color=INK
        )
        for extension in FORMATS:
            fig.savefig(
                self.output / f"{name}.{extension}", dpi=170, bbox_inches="tight"
            )
        plt.close(fig)
        self.gallery.append((name, title, caption))

    def panels(self, height=4.5):
        return plt.subplots(1, 3, figsize=(13.2, height), layout="constrained")

    def splits(self):
        fig, ax = plt.subplots(figsize=(10.5, 4.3), layout="constrained")
        stages = ("train", "val", "test")
        stage_colors = ("#35566F", "#7D9DB1", "#D7A94E")
        x = np.arange(3)
        for idx, (part, color) in enumerate(zip_exact(stages, stage_colors)):
            vals = [
                load_json(self.run_file(self.group(d)[0], "config.json"))["audit"][
                    part
                ]["documents"]
                for d in DATASETS
            ]
            bars = ax.bar(
                x + (idx - 1) * 0.24, vals, width=0.22, color=color, label=part.title()
            )
            ax.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=3, fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(100, 160000)
        ax.set_ylabel("Documents (log scale)")
        ax.set_xticks(x, [TITLES[d] for d in DATASETS])
        ax.grid(axis="y")
        ax.legend(ncol=3, loc="upper left")
        self.save(
            fig,
            "01_dataset_splits",
            "Fixed train, validation and test splits",
            "All three test sets contain 500 documents; the log scale accommodates different training set sizes.",
        )

    def quality(self):
        metrics = (
            ("precision_char", "Precision"),
            ("recall_char", "Recall"),
            ("f1_char", "F1"),
            ("complete_mentions", "Complete mentions"),
        )
        fig, axes = self.panels(4.5)
        for ax, dataset in zip_exact(axes, DATASETS):
            for idx, row in enumerate(self.group(dataset, True)):
                y = np.arange(len(metrics)) + (idx - 0.5) * 0.28
                vals = [100 * float(row[m]) for m, _ in metrics]
                color = COLORS[backbone(row)]
                ax.barh(y, [5] * len(vals), left=95, height=0.25, color="#E8EDF2")
                ax.barh(
                    y,
                    [v - 95 for v in vals],
                    left=95,
                    height=0.25,
                    color=color,
                    label=backbone(row),
                    zorder=3,
                )
                for value, pos in zip_exact(vals, y):
                    ax.annotate(
                        f"{value:.2f}",
                        (value, pos),
                        xytext=(5, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        color=color,
                        fontsize=9,
                    )
            ax.set_title(TITLES[dataset])
            ax.set_yticks(range(len(metrics)), [n for _, n in metrics])
            ax.invert_yaxis()
            ax.set_xlim(95, 101.05)
            ax.set_xticks([95, 96, 97, 98, 99, 100])
            ax.set_xlabel("Test score (%) · zoomed from 95%")
            ax.grid(axis="x")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, -0.37), ncol=2)
        self.save(
            fig,
            "02_masking_quality",
            "Character-level masking quality",
            "Validation-selected checkpoints only. Bars start at 95%, not zero; gray tracks end at 100%. Higher is better.",
        )

    def typed_gap(self):
        fig, axes = self.panels(4.5)
        for ax, dataset in zip_exact(axes, DATASETS):
            rows = self.group(dataset)
            for i, row in enumerate(rows):
                strict = 100 * float(row["strict_entity_f1"])
                char = 100 * float(row["f1_char"])
                c = COLORS[backbone(row)]
                ax.plot([strict, char], [i, i], color=c, alpha=0.55, linewidth=2)
                ax.scatter(
                    strict, i, facecolors="white", edgecolors=c, s=52, linewidths=1.8
                )
                ax.scatter(char, i, color=c, s=52)
                ax.annotate(
                    f"{strict:.2f}",
                    (strict, i),
                    xytext=(-5, 9),
                    textcoords="offset points",
                    ha="right",
                    fontsize=8,
                    color=c,
                )
                ax.annotate(
                    f"{char:.2f}",
                    (char, i),
                    xytext=(5, -12),
                    textcoords="offset points",
                    ha="left",
                    fontsize=8,
                    color=c,
                )
            ax.set_yticks(range(len(rows)), [label(r) for r in rows])
            ax.set_ylim(len(rows) - 0.5, -0.6)
            ax.set_xlim(85, 102.2)
            ax.set_xticks([86, 90, 94, 98, 100])
            ax.set_title(TITLES[dataset])
            ax.set_xlabel("Test F1 (%)")
            ax.grid(axis="x")
        from matplotlib.lines import Line2D

        axes[0].legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor=INK,
                    linestyle="none",
                    label="Strict typed spans",
                ),
                Line2D(
                    [],
                    [],
                    marker="o",
                    color=INK,
                    linestyle="none",
                    label="Character masking",
                ),
            ],
            loc="lower left",
            bbox_to_anchor=(0, -0.36),
        )
        self.save(
            fig,
            "03_entity_character_gap",
            "Strict entities vs character masking",
            "All eight runs. Open dots require exact type and boundaries; filled dots score covered characters regardless of type.",
        )

    def curves(self, metric, name, title, caption):
        fig, axes = self.panels(4.8)
        for ax, dataset in zip_exact(axes, DATASETS):
            for row in self.group(dataset):
                history = load_json(self.run_file(row, "history.json"))
                epochs = [h["epoch"] for h in history]
                if metric == "loss":
                    values = [h["training_loss"] for h in history]
                else:
                    values = [100 * h["validation"][metric]["f1"] for h in history]
                color = COLORS[backbone(row)]
                chosen = key(row) in self.selected
                ax.plot(
                    epochs,
                    values,
                    color=color,
                    label=label(row),
                    marker="o",
                    markersize=3.5,
                    linestyle="-" if chosen else "--",
                    linewidth=1.8,
                    alpha=1 if chosen else 0.72,
                )
                best_index = epochs.index(int(row["best_epoch"]))
                ax.scatter(
                    epochs[best_index],
                    values[best_index],
                    marker="*" if chosen else "o",
                    s=105 if chosen else 55,
                    facecolor=color if chosen else "white",
                    edgecolor=color,
                    zorder=5,
                    linewidth=1.2,
                )
            ax.set_title(TITLES[dataset])
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y")
            if metric == "loss":
                ax.set_yscale("log")
                ax.set_ylabel("Mean training loss (log scale)")
            else:
                ax.set_ylabel("Validation F1 (%)")
                ax.set_ylim(top=100.25)
            ax.legend(fontsize=8, loc="best")
        self.save(fig, name, title, caption)

    def training_time(self):
        fig, axes = self.panels(4.2)
        for ax, dataset in zip_exact(axes, DATASETS):
            rows = self.group(dataset)
            vals = [float(r["training_validation_seconds"]) / 60 for r in rows]
            bars = ax.barh(
                range(len(rows)), vals, color=[COLORS[backbone(r)] for r in rows]
            )
            ax.set_yticks(range(len(rows)), [label(r) for r in rows])
            ax.invert_yaxis()
            ax.set_xlim(0, max(vals) * 1.28)
            ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
            ax.set_xlabel("Elapsed minutes")
            ax.set_title(TITLES[dataset])
            ax.grid(axis="x")
        self.save(
            fig,
            "07_training_time",
            "Training and validation time",
            "All eight runs; separate horizontal scales per dataset. Includes model initialization/checkpoint work before test starts.",
        )

    def latency(self):
        fig, ax = plt.subplots(figsize=(10.8, 6), layout="constrained")
        rows = [r for d in DATASETS for r in self.group(d, True)]
        for idx, row in enumerate(rows):
            median = float(row["median_inference_ms"])
            p95 = float(row["p95_inference_ms"])
            c = COLORS[backbone(row)]
            ax.plot([median, p95], [idx, idx], color=c, alpha=0.6, linewidth=2.2)
            ax.scatter(median, idx, color=c, s=50, zorder=4)
            ax.scatter(
                p95, idx, facecolor="white", edgecolor=c, linewidth=1.8, s=60, zorder=4
            )
            ax.annotate(
                f"{median:.1f}",
                (median, idx),
                xytext=(-7, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color=c,
            )
            ax.annotate(
                f"{p95:.1f}",
                (p95, idx),
                xytext=(7, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=c,
            )
        ax.set_xscale("log")
        ax.set_xlim(4, 280)
        ax.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
        ax.set_xlabel("Milliseconds per document (log scale)")
        ax.set_yticks(
            range(len(rows)),
            [f"{TITLES[r['dataset']]}  |  {backbone(r)}" for r in rows],
        )
        ax.invert_yaxis()
        ax.grid(axis="x", which="both")
        for k in (1.5, 3.5):
            ax.axhline(k, color=GRID)
        from matplotlib.lines import Line2D

        ax.legend(
            handles=[
                Line2D([], [], marker="o", color=INK, linestyle="none", label="Median"),
                Line2D(
                    [],
                    [],
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor=INK,
                    linestyle="none",
                    label="95th percentile",
                ),
            ],
            loc="upper right",
        )
        self.save(
            fig,
            "08_inference_latency",
            "Local inference latency on Apple MPS",
            "Six selected checkpoints; warmed model, sequential documents. Includes tokenization, forward pass, decoding and masking; excludes HTTP and model loading.",
        )

    def error_totals(self):
        fig, axes = self.panels(4.5)
        for ax, dataset in zip_exact(axes, DATASETS):
            rows = self.group(dataset)
            y = np.arange(len(rows))
            for i, (field, color, name) in enumerate(
                (
                    ("fn_char", FN, "FN · not hidden"),
                    ("fp_char", FP, "FP · extra masking"),
                )
            ):
                vals = [int(r[field]) for r in rows]
                bars = ax.barh(
                    y + (i - 0.5) * 0.30, vals, height=0.28, color=color, label=name
                )
                ax.bar_label(bars, labels=[str(v) for v in vals], padding=3, fontsize=8)
            ax.set_yticks(y, [label(r) for r in rows])
            ax.invert_yaxis()
            ax.set_title(TITLES[dataset])
            ax.set_xlim(
                0, max(int(r[k]) for r in rows for k in ("fp_char", "fn_char")) * 1.32
            )
            ax.set_xlabel("Characters")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.grid(axis="x")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, -0.38))
        self.save(
            fig,
            "09_character_errors",
            "Residual PII and extra masking",
            "Character-level disagreements with the fixed reference. Separate scales per dataset; FP is not proof that a fragment is non-sensitive.",
        )

    def missed_mentions(self):
        fig, axes = self.panels(4.3)
        for ax, dataset in zip_exact(axes, DATASETS):
            rows = self.group(dataset, True)
            y = np.arange(len(rows))
            full = [int(r["full_miss"]) for r in rows]
            partial = [int(r["partial_miss"]) for r in rows]
            b1 = ax.barh(y - 0.17, full, height=0.30, color=FN, label="Fully missed")
            b2 = ax.barh(
                y + 0.17,
                partial,
                height=0.30,
                color="#E18E94",
                label="Partially masked",
            )
            ax.bar_label(b1, padding=3)
            ax.bar_label(b2, padding=3)
            ax.set_yticks(y, [backbone(r) for r in rows])
            ax.invert_yaxis()
            ax.set_title(TITLES[dataset])
            maxv = max(full + partial)
            ax.set_xlim(0, max(1, maxv * 1.3))
            ax.set_xlabel("Gold mentions")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.grid(axis="x")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, -0.35))
        self.save(
            fig,
            "10_missed_mentions",
            "Fully missed and partially masked mentions",
            "Only the six selected checkpoints. A partially masked mention has at least one uncovered gold character.",
        )

    def class_rows(self, row):
        return {r["type"]: r for r in self.classes if key(r) == key(row)}

    def class_errors(self, dataset, number):
        rows = self.group(dataset, True)
        records = [self.class_rows(r) for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
        for ax, field, title in zip_exact(
            axes,
            ("fn_chars", "fp_chars"),
            ("Missed characters (FN)", "Extra characters (FP)"),
        ):
            kinds = sorted(
                set().union(*(set(r) for r in records)),
                key=lambda k: (
                    -sum(int(r.get(k, {}).get(field, 0)) for r in records),
                    k,
                ),
            )
            kinds = [
                k
                for k in kinds
                if any(int(r.get(k, {}).get(field, 0)) for r in records)
            ][:7]
            ax.set_title(title)
            if not kinds:
                ax.text(
                    0.5,
                    0.5,
                    "No character errors",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=13,
                    color="#536577",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            y = np.arange(len(kinds))
            greatest = 1
            for i, (record, row) in enumerate(zip_exact(records, rows)):
                vals = [int(record.get(k, {}).get(field, 0)) for k in kinds]
                greatest = max(greatest, max(vals))
                bars = ax.barh(
                    y + (i - 0.5) * 0.30,
                    vals,
                    height=0.28,
                    color=COLORS[backbone(row)],
                    label=backbone(row),
                )
                ax.bar_label(bars, padding=3, fontsize=8)
            ax.set_yticks(y, [k.replace("_", " ") for k in kinds], fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, greatest * 1.28)
            ax.set_xlabel("Characters")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(axis="x")
        self.save(
            fig,
            f"{number:02d}_errors_{dataset}",
            f"{TITLES[dataset]} — errors by PII category",
            "Top seven categories by combined error count. FN attributed to the gold class; FP to the predicted class. Categories may differ by corpus.",
        )

    def per_type_f1(self, dataset, number):
        rows = self.group(dataset, True)
        rec = [self.class_rows(r) for r in rows]
        kinds = sorted(
            (k for k, r in rec[0].items() if int(r["entity_support"]) > 0),
            key=lambda k: (-int(rec[0][k]["entity_support"]), k),
        )
        fig, ax = plt.subplots(
            figsize=(10.6, max(4.2, 0.40 * len(kinds) + 1.8)), layout="constrained"
        )
        for i, (record, row) in enumerate(zip_exact(rec, rows)):
            vals = [100 * float(record[k]["entity_f1"]) for k in kinds]
            ax.scatter(
                vals,
                np.arange(len(kinds)) + (i - 0.5) * 0.27,
                color=COLORS[backbone(row)],
                label=backbone(row),
                s=32,
                zorder=4,
            )
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks(
            range(len(kinds)),
            [
                f"{k.replace('_', ' ')}  (n={rec[0][k]['entity_support']})"
                for k in kinds
            ],
        )
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.set_xlabel("Strict typed entity F1 (%)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, -0.13), ncol=2)
        self.save(
            fig,
            f"{number:02d}_entity_f1_{dataset}",
            f"{TITLES[dataset]} — typed entity F1 by class",
            "Only classes with nonzero test gold support are included. n is the number of gold mentions; low-support values are descriptive, not robust estimates.",
        )

    def write_gallery(self):
        cards = "\n".join(
            f"<section><h2>{html.escape(title)}</h2><p>{html.escape(caption)}</p>"
            f'<a href="{name}.svg"><img src="{name}.png" alt="{html.escape(title)}" loading="lazy"></a>'
            f'<p class="links"><a href="{name}.png">PNG</a> · <a href="{name}.svg">SVG</a></p></section>'
            for name, title, caption in self.gallery
        )
        (self.output / "index.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width, initial-scale=1"><title>NER research figures</title>'
            "<style>body{font:16px/1.6 system-ui,sans-serif;background:#f1f5f8;color:#263247;"
            "max-width:1180px;margin:0 auto;padding:32px 20px}h1{font-size:30px}h2{font-size:20px}"
            "section{background:white;border:1px solid #dce3eb;border-radius:12px;padding:20px;"
            "margin:20px 0}img{display:block;width:100%;height:auto}p{margin:8px 0;color:#516174}"
            "a{color:#157a84}.links{font-size:14px}</style><main><h1>Local PII Detection — Figures</h1>"
            "<p>RuBERT vs XLM-RoBERTa · three fixed datasets · eight training runs, six selected checkpoints. "
            "Click a figure to open the vector version.</p>" + cards + "</main></html>",
            encoding="utf-8",
        )

    def build(self):
        self.splits()
        self.quality()
        self.typed_gap()
        self.curves(
            "strict_span_micro",
            "04_validation_entity_f1",
            "Validation: strict typed entity F1",
            "Stars mark the final validation-selected runs; outlined circles mark the best epoch of the other runs. Short and long schedules are separate runs.",
        )
        self.curves(
            "char_mask",
            "05_validation_character_f1",
            "Validation: character masking F1",
            "Checkpoint markers show the epoch selected by strict entity F1, not the maximum character F1.",
        )
        self.curves(
            "loss",
            "06_training_loss",
            "Training loss by epoch",
            "Token-level mean training loss; logarithmic scale. Stars/circles mark the strict-validation-selected epoch, not minimum loss.",
        )
        self.training_time()
        self.latency()
        self.error_totals()
        self.missed_mentions()
        for i, dataset in enumerate(DATASETS, 11):
            self.class_errors(dataset, i)
        for i, dataset in enumerate(DATASETS, 14):
            self.per_type_f1(dataset, i)
        self.write_gallery()
        print(f"Generated {len(self.gallery)} figures in PNG and SVG: {self.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/stage1")
    parser.add_argument("--output", type=Path, default=ROOT / "research_report")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate figures from portable report results",
    )
    args = parser.parse_args()
    if not args.figures_only:
        export_results(args.source.resolve(), args.output / "results")
    Figures(args.output / "results", args.output / "figures").build()


if __name__ == "__main__":
    main()
