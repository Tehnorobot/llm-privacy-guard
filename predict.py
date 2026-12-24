"""Run a selected checkpoint on one document without an evaluator or gold data."""

import argparse
import json
from pathlib import Path

from transformers import AutoModelForTokenClassification, AutoTokenizer

from ner import encode, encode_compact
from train import infer

ROOT = Path(__file__).resolve().parent


def predict(checkpoint, text, device="cpu"):
    checkpoint = Path(checkpoint).resolve()
    registry = json.loads((ROOT / "results/selected_models.json").read_text())
    entry = next(
        (
            item
            for item in registry
            if checkpoint.parts[-5:] == Path(item["checkpoint"]).parts
        ),
        None,
    )
    if entry is None:
        raise ValueError(
            "Use the full extracted checkpoint path from selected_models.json"
        )
    cfg = json.loads(
        (
            ROOT
            / "results/experiments"
            / entry["dataset"]
            / entry["run"]
            / "config.json"
        ).read_text()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, use_fast=True
    )
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, local_files_only=True, attn_implementation="sdpa"
    ).to(device)
    labels = cfg["bio_labels"]
    if [model.config.id2label[i] for i in range(len(labels))] != labels:
        raise ValueError("Unexpected checkpoint label mapping")
    rows = [{"text": text, "entities": [], "ignore_regions": []}]
    coder = encode_compact if cfg.get("compact") else encode
    encoded = coder(
        rows,
        tokenizer,
        labels,
        cfg["max_length"],
        cfg["stride"],
        sentencepiece_offsets=cfg["model"] == "FacebookAI/xlm-roberta-base",
    )
    _, predictions = infer(model, tokenizer, encoded, rows, labels, device, 8)
    return [{"start": a, "end": b, "type": t} for a, b, t in predictions[0]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    import sys

    text = sys.stdin.read()
    print(json.dumps(predict(args.checkpoint, text, args.device), ensure_ascii=False))
