"""Local, offline RuBERT token-classification experiment on prepared JSONL splits."""

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import transformers
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
)

from ner import (
    decode,
    encode,
    encode_compact,
    file_hash,
    metrics,
    read_splits,
    select_train_windows,
)

ROOT = Path(__file__).resolve().parent
MODEL = "DeepPavlov/rubert-base-cased"
REVISION = "4036cab694767a299f2b9e6492909664d9414229"
MODEL_REVISIONS = {
    MODEL: REVISION,
    "FacebookAI/xlm-roberta-base": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
}


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def load_tokenizer(model_name=MODEL):
    return AutoTokenizer.from_pretrained(
        model_name,
        revision=MODEL_REVISIONS[model_name],
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )


def load_model(labels, model_name=MODEL):
    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        revision=MODEL_REVISIONS[model_name],
        local_files_only=True,
        trust_remote_code=False,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
        attn_implementation="sdpa",
    )


def batches(windows, batch_size, seed=None):
    # Sort within shuffled buckets to reduce padding, then shuffle the batches.
    order = list(range(len(windows)))
    if seed is None:
        order.sort(key=lambda i: len(windows[i]["input_ids"]))
    else:
        rng = random.Random(seed)
        rng.shuffle(order)
        bucket = batch_size * 32
        order = [
            i
            for start in range(0, len(order), bucket)
            for i in sorted(
                order[start : start + bucket],
                key=lambda i: len(windows[i]["input_ids"]),
            )
        ]
    result = [
        [windows[i] for i in order[j : j + batch_size]]
        for j in range(0, len(order), batch_size)
    ]
    if seed is not None:
        rng.shuffle(result)
    return result


def model_inputs(windows, collator, device, with_labels):
    examples = []
    for w in windows:
        ids = w["input_ids"]
        row = {
            "input_ids": ids.tolist() if hasattr(ids, "tolist") else ids,
            "attention_mask": w.get("attention_mask", [1] * len(ids)),
        }
        if with_labels:
            target = w["labels"]
            row["labels"] = target.tolist() if hasattr(target, "tolist") else target
        examples.append(row)
    batch = collator(examples)
    return {k: v.to(device) for k, v in batch.items()}


def infer(model, tokenizer, encoded, rows, labels, device, batch_size):
    windows, offsets, _ = encoded
    tags = [[None] * len(o) for o in offsets]
    collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
    model.eval()
    with torch.inference_mode():
        for batch in batches(windows, batch_size):
            ids = (
                model(**model_inputs(batch, collator, device, False))
                .logits.argmax(-1)
                .cpu()
            )
            for w, result in zip(batch, ids.tolist(), strict=True):
                for pos, index in zip(w["positions"], result):
                    if pos >= 0:
                        tags[w["doc"]][pos] = labels[index]
    if any(tag is None for doc in tags for tag in doc):
        raise RuntimeError("Missing predicted token")
    predictions = [
        decode(r["text"], o, t) for r, o, t in zip(rows, offsets, tags, strict=True)
    ]
    classes = [label[2:] for label in labels if label.startswith("B-")]
    return metrics(rows, predictions, classes), predictions


def train_group(model, group, collator, device):
    # Token-weighted gradient accumulation, including the last partial group.
    counts = [sum(x != -100 for w in batch for x in w["labels"]) for batch in group]
    total = sum(counts)
    loss_sum = 0.0
    for batch, count in zip(group, counts, strict=True):
        if not count:
            continue
        loss = model(**model_inputs(batch, collator, device, True)).loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite training loss")
        loss_sum += float(loss.detach().cpu()) * count
        (loss * (count / total)).backward()
    return loss_sum, total


def report(path, result, epoch, dataset="RedMadRobot"):
    lines = [
        f"# {dataset} NER — test",
        "",
        f"Best validation checkpoint: epoch {epoch}",
        "",
        f"Documents: {result['documents']}",
        "",
        "| Metric | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("Strict typed spans", "strict_span_micro"),
        ("Character masking", "char_mask"),
    ):
        m = result[key]
        lines.append(
            f"| {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Macro F1 (classes present in test): {result['strict_span_macro_f1']:.4f}",
            f"Fully masked mentions: {result['complete_mentions']:.4f}",
            f"Exact documents: {result['exact_documents']:.4f}",
            "",
            "| Class | Gold mentions | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cls, m in result["by_type"].items():
        lines.append(
            f"| {cls} | {m['support']} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_REVISIONS), default=MODEL)
    parser.add_argument(
        "--data", type=Path, default=ROOT.parent / "datasets/seed-42/redmadrobot"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/redmadrobot/rubert-v1"
    )
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--eval-batch-size", type=int, help="Defaults to training batch size"
    )
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use compact integer arrays for very long documents",
    )
    parser.add_argument(
        "--negative-window-ratio",
        type=float,
        help="Cap O-only train windows per positive window; default keeps all",
    )
    parser.add_argument(
        "--allow-boundary-expansion",
        action="store_true",
        help="Label a whole token even if it straddles a gold boundary; keep original gold",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Faster training if activation memory fits the GPU",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-steps", type=int, help="Smoke train; skips test and uses 32 val docs"
    )
    parser.add_argument(
        "--check", action="store_true", help="Only validate data and tokenize"
    )
    parser.add_argument(
        "--check-model", action="store_true", help="With --check: load cached weights"
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.grad_accum) < 1 or args.lr <= 0:
        parser.error("Training parameters must be positive")
    if args.eval_batch_size is not None and args.eval_batch_size < 1:
        parser.error("Evaluation batch size must be positive")
    if args.negative_window_ratio is not None and (
        not math.isfinite(args.negative_window_ratio) or args.negative_window_ratio < 0
    ):
        parser.error("Negative window ratio must be finite and nonnegative")
    eval_batch_size = args.eval_batch_size or args.batch_size
    if not 16 <= args.max_length <= 512 or not 0 <= args.stride < args.max_length - 2:
        parser.error("Invalid token window")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.check_model and not args.check:
        parser.error("--check-model is only used with --check")
    if not args.check and args.output.exists():
        parser.error("Output exists; choose a different run path")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rows, labels = read_splits(args.data)
    tokenizer = load_tokenizer(args.model)

    def encode_part(part):
        opts = {
            "allow_boundary_expansion": args.allow_boundary_expansion,
            "sentencepiece_offsets": args.model == "FacebookAI/xlm-roberta-base",
        }
        if args.compact:
            return encode_compact(
                rows[part],
                tokenizer,
                labels,
                args.max_length,
                args.stride,
                training_only=part == "train",
                **opts,
            )
        return encode(
            rows[part], tokenizer, labels, args.max_length, args.stride, **opts
        )

    encoded = {part: encode_part(part) for part in rows}
    audit = {part: value[2] for part, value in encoded.items()}
    train_windows = select_train_windows(
        encoded["train"][0], args.negative_window_ratio, args.seed
    )
    if not train_windows:
        raise ValueError("No supervised training windows")
    audit["train"]["selected_windows"] = len(train_windows)
    audit["train"]["selected_documents"] = len({w["doc"] for w in train_windows})
    print(
        json.dumps({"data": audit, "bio_labels": labels}, ensure_ascii=False, indent=2),
        flush=True,
    )
    if args.check:
        if args.check_model:
            model = load_model(labels, args.model)
            print(
                f"Cached model OK: {sum(p.numel() for p in model.parameters()):,} parameters"
            )
        return
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; run from native macOS Terminal")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.max_steps is not None:
        rows["val"] = rows["val"][:32]
        encoded["val"] = encode_part("val")
    # Release the discarded windows if a negative-window cap was used.
    del encoded["train"]
    updates_per_epoch = math.ceil(
        math.ceil(len(train_windows) / args.batch_size) / args.grad_accum
    )
    total_updates = args.epochs * updates_per_epoch
    if args.max_steps is not None:
        total_updates = min(total_updates, args.max_steps)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "data": str(args.data.resolve()),
        "output": str(output),
        "model": args.model,
        "revision": MODEL_REVISIONS[args.model],
        "bio_labels": labels,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "files": {
            part: file_hash(args.data / part / "evaluation.jsonl") for part in rows
        },
        "script_sha256": {
            name: file_hash(ROOT / name) for name in ("train.py", "ner.py")
        },
        "audit": audit,
        "smoke_only": args.max_steps is not None,
    }
    save_json(output / "config.json", config)
    start = time.monotonic()

    def log(event, **details):
        row = {
            "event": event,
            "elapsed_seconds": round(time.monotonic() - start, 1),
            **details,
        }
        with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    save_json(output / "status.json", {"status": "running", "pid": os.getpid()})
    try:
        model = load_model(labels, args.model).to(device)
        if not args.no_gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            (
                no_decay if name.endswith("bias") or "LayerNorm" in name else decay
            ).append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.01},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=args.lr,
            foreach=False,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * total_updates), total_updates
        )
        step, best_f1, best_epoch, history = 0, -1.0, 0, []
        log(
            "started",
            device=str(device),
            updates=total_updates,
            training_windows=len(train_windows),
        )
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_batches = batches(train_windows, args.batch_size, args.seed + epoch)
            loss_sum, tokens = 0.0, 0
            for start_batch in range(0, len(epoch_batches), args.grad_accum):
                optimizer.zero_grad(set_to_none=True)
                loss, count = train_group(
                    model,
                    epoch_batches[start_batch : start_batch + args.grad_accum],
                    collator,
                    device,
                )
                if not count:
                    continue
                loss_sum += loss
                tokens += count
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                step += 1
                if step == 1 or step % 10 == 0 or step == total_updates:
                    log(
                        "training",
                        epoch=epoch,
                        step=step,
                        total_updates=total_updates,
                        loss=round(loss_sum / tokens, 5),
                        lr=scheduler.get_last_lr()[0],
                    )
                if step >= total_updates:
                    break
            val, _ = infer(
                model,
                tokenizer,
                encoded["val"],
                rows["val"],
                labels,
                device,
                eval_batch_size,
            )
            f1 = val["strict_span_micro"]["f1"]
            record = {
                "epoch": epoch,
                "step": step,
                "training_loss": loss_sum / tokens,
                "validation": val,
            }
            history.append(record)
            save_json(output / "history.json", history)
            log(
                "validation",
                epoch=epoch,
                span=val["strict_span_micro"],
                char=val["char_mask"],
            )
            if f1 > best_f1:
                # Save to a fresh directory, so an interrupted save cannot corrupt the earlier best.
                checkpoint = output / "checkpoints" / f"epoch-{epoch:02d}"
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
                best_f1, best_epoch = f1, epoch
                save_json(
                    output / "best.json",
                    {
                        "epoch": epoch,
                        "f1": f1,
                        "path": str(checkpoint.relative_to(output)),
                    },
                )
                log("checkpoint_saved", epoch=epoch, f1=f1, path=str(checkpoint))
            if step >= total_updates:
                break
        if args.max_steps is None:
            # Release optimizer state, scheduler references and parameters before loading best.
            del scheduler, optimizer, model, decay, no_decay, param
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            best = json.loads((output / "best.json").read_text())
            model = AutoModelForTokenClassification.from_pretrained(
                output / best["path"], local_files_only=True, attn_implementation="sdpa"
            ).to(device)
            log("test_started", documents=len(rows["test"]), best_epoch=best_epoch)
            result, predictions = infer(
                model,
                tokenizer,
                encoded["test"],
                rows["test"],
                labels,
                device,
                eval_batch_size,
            )
            save_json(output / "test_metrics.json", result)
            with (output / "test_predictions.jsonl").open(
                "w", encoding="utf-8"
            ) as stream:
                for row, spans in zip(rows["test"], predictions, strict=True):
                    stream.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "entities": [
                                    {"start": a, "end": b, "type": category}
                                    for a, b, category in spans
                                ],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            report(output / "report.md", result, best_epoch, args.data.name)
            log(
                "test_completed",
                span=result["strict_span_micro"],
                char=result["char_mask"],
            )
        save_json(
            output / "status.json",
            {
                "status": "completed",
                "best_epoch": best_epoch,
                "best_validation_f1": best_f1,
                "smoke_only": args.max_steps is not None,
            },
        )
    except BaseException as error:
        save_json(
            output / "status.json",
            {
                "status": "interrupted"
                if isinstance(error, KeyboardInterrupt)
                else "failed",
                "error": type(error).__name__,
            },
        )
        log("stopped", error=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
