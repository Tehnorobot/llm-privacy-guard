"""Document-level BIO encoding, decoding and metrics for the fixed PII splits."""

import hashlib
import json
import random
from collections import Counter
from itertools import pairwise

import numpy as np


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_splits(directory):
    splits = {}
    seen_ids, seen_texts = set(), set()
    manifest_path = directory.parent / "selection.json"
    hashes = (
        json.loads(manifest_path.read_text())["files"] if manifest_path.exists() else {}
    )
    for name in ("train", "val", "test"):
        folder = directory / name
        for filename in ("evaluation.jsonl", "ids.txt"):
            expected = hashes.get(f"{directory.name}/{name}/{filename}")
            if expected and file_hash(folder / filename) != expected:
                raise ValueError(f"{name}: file hash changed: {filename}")
        with (folder / "evaluation.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if (
            not rows
            or [r["id"] for r in rows] != (folder / "ids.txt").read_text().splitlines()
        ):
            raise ValueError(f"{name}: missing rows or mismatching ID list")
        for row in rows:
            if row["dataset"] != directory.name:
                raise ValueError("Unexpected dataset name")
            text = row["text"]
            if not text.strip():
                raise ValueError(f"Empty text: {row['id']}")
            spans = sorted(row["entities"], key=lambda e: (e["start"], e["end"]))
            for e in spans + row["ignore_regions"]:
                if not 0 <= e["start"] < e["end"] <= len(text):
                    raise ValueError(f"Invalid annotation: {row['id']}")
            if any(a["end"] > b["start"] for a, b in pairwise(spans)):
                raise ValueError(f"Overlapping gold entities: {row['id']}")
            if any(
                overlap((e["start"], e["end"]), g)
                for e in spans
                for g in row["ignore_regions"]
            ):
                raise ValueError(f"Gold/ignore overlap: {row['id']}")
        ids = {r["id"] for r in rows}
        texts = {" ".join(r["text"].casefold().split()) for r in rows}
        if len(ids) != len(rows) or ids & seen_ids or texts & seen_texts:
            raise ValueError(f"Duplicate ID or cross-split text overlap: {name}")
        seen_ids.update(ids)
        seen_texts.update(texts)
        splits[name] = rows
    classes = sorted({e["type"] for r in splits["train"] for e in r["entities"]})
    for name in ("val", "test"):
        if {e["type"] for r in splits[name] for e in r["entities"]} - set(classes):
            raise ValueError(f"{name} contains a class absent from train")
    return splits, ["O"] + [f"{p}-{c}" for c in classes for p in ("B", "I")]


def overlap(offset, span):
    return offset[0] < span["end"] and span["start"] < offset[1]


def normalized_offsets(text, ids, offsets, tokenizer, sentencepiece_offsets):
    """Keep disjoint lexical spans; normalization artifacts are context only."""
    if not sentencepiece_offsets:
        if any(not 0 <= a < b <= len(text) for a, b in offsets):
            raise ValueError("Invalid token offsets")
        return [tuple(o) for o in offsets]
    marker = tokenizer.convert_tokens_to_ids("▁")
    if tokenizer.convert_ids_to_tokens(marker) != "▁":
        raise ValueError("Expected standalone SentencePiece marker")
    result = []
    previous = None
    for token, (a, b) in zip(ids, offsets, strict=True):
        if not 0 <= a <= b <= len(text):
            raise ValueError("Invalid tokenizer offsets")
        if token == marker:
            result.append((0, 0))
            continue
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a >= b:
            result.append((0, 0))
        elif previous is not None and a < result[previous][1]:
            # NFKC/SentencePiece can tokenize one source character (e.g. …)
            # multiple times. Give the first token of that group the union of
            # source offsets and keep the remaining tokens as context only.
            left, right = result[previous]
            result[previous] = (min(a, left), max(b, right))
            result.append((0, 0))
        else:
            previous = len(result)
            result.append((a, b))
    lexical = [o for o in result if o[0] < o[1]]
    if any(a[1] > b[0] for a, b in pairwise(lexical)):
        raise ValueError("Overlapping lexical token offsets")
    return result


def encode(
    rows,
    tokenizer,
    labels,
    max_length,
    stride,
    *,
    allow_boundary_expansion=False,
    sentencepiece_offsets=False,
):
    """Tokenize each text once, use the most central window for each token.

    All positions not owned by a window and all ignored tokens have loss -100.
    Therefore overlap does not duplicate training targets; BIO stays document-global.
    When explicitly enabled, tokens crossing a gold boundary are labelled in full.
    Reference spans are never changed, so exact evaluation still penalizes the expansion.
    """
    label2id = {label: i for i, label in enumerate(labels)}
    if not tokenizer.is_fast or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected fast BERT tokenizer with CLS and SEP")
    capacity = max_length - 2
    if not 0 <= stride < capacity:
        raise ValueError("Invalid stride")
    windows, all_offsets = [], []
    audit = Counter()
    for doc, row in enumerate(rows):
        tok = tokenizer(
            row["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        ids = tok["input_ids"]
        offsets = normalized_offsets(
            row["text"], ids, tok["offset_mapping"], tokenizer, sentencepiece_offsets
        )
        if not ids:
            raise ValueError(f"Empty or invalid token offsets: {row['id']}")
        all_offsets.append(offsets)
        entities = sorted(row["entities"], key=lambda e: e["start"])
        tags, previous, covered = [], None, [[] for _ in entities]
        for offset in offsets:
            if offset[0] == offset[1]:
                # The marker attends to context but has no corresponding text.
                tags.append(-100)
                audit["non_text_tokens"] += 1
                continue
            hits = [i for i, e in enumerate(entities) if overlap(offset, e)]
            ignored = any(overlap(offset, g) for g in row["ignore_regions"])
            if len(hits) > 1 or (hits and ignored):
                raise ValueError(f"Ambiguous token: {row['id']}")
            if ignored:
                tags.append(-100)
                audit["ignored_tokens"] += 1
            elif hits:
                e = hits[0]
                covered[e].append(offset)
                prefix = "I" if e == previous else "B"
                tags.append(label2id[f"{prefix}-{entities[e]['type']}"])
            else:
                tags.append(label2id["O"])
            previous = hits[0] if hits else None
        for e, ranges in zip(entities, covered, strict=True):
            if not ranges:
                raise ValueError(f"Gold entity has no tokens: {row['id']}")
            if (ranges[0][0], ranges[-1][1]) != (e["start"], e["end"]):
                if allow_boundary_expansion:
                    audit["boundary_expanded_entities"] += 1
                    audit[f"boundary_expanded:{e['type']}"] += 1
                    continue
                raise ValueError(
                    f"Gold boundary is not representable by tokens: {row['id']}"
                )
        ranges = []
        start = 0
        while True:
            end = min(start + capacity, len(ids))
            ranges.append((start, end))
            if end == len(ids):
                break
            start = end - stride
        owners = {}
        for window, (start, end) in enumerate(ranges):
            for pos in range(start, end):
                score = min(pos - start, end - 1 - pos)
                if pos not in owners or score > owners[pos][0]:
                    owners[pos] = (score, window)
        for window, (start, end) in enumerate(ranges):
            # Keep ownership at inference even for ignored positions; evaluation
            # removes ignored gold regions separately, not from model output.
            owned = [
                pos if owners[pos][1] == window else -1 for pos in range(start, end)
            ]
            target = [tags[pos] if pos >= 0 else -100 for pos in owned]
            input_ids = [
                tokenizer.cls_token_id,
                *ids[start:end],
                tokenizer.sep_token_id,
            ]
            windows.append(
                {
                    "doc": doc,
                    "positions": [-1, *owned, -1],
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": [-100, *target, -100],
                }
            )
        audit["tokens"] += len(ids)
        audit["documents"] += 1
        audit["long_documents"] += len(ranges) > 1
        audit["windows"] += len(ranges)
        audit["entities"] += len(entities)
    return windows, all_offsets, dict(audit)


def encode_compact(
    rows,
    tokenizer,
    labels,
    max_length,
    stride,
    *,
    allow_boundary_expansion=False,
    training_only=False,
    sentencepiece_offsets=False,
):
    """Same document-global BIO and window ownership, using compact integer arrays."""
    label2id = {label: i for i, label in enumerate(labels)}
    if not tokenizer.is_fast or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected fast BERT tokenizer with CLS and SEP")
    capacity = max_length - 2
    if not 0 <= stride < capacity:
        raise ValueError("Invalid stride")
    windows, all_offsets = [], []
    audit = Counter()
    for doc, row in enumerate(rows):
        tok = tokenizer(
            row["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        ids = np.asarray(tok["input_ids"], dtype=np.int32)
        raw_offsets = (
            normalized_offsets(row["text"], ids, tok["offset_mapping"], tokenizer, True)
            if sentencepiece_offsets
            else tok["offset_mapping"]
        )
        offsets = np.asarray(raw_offsets, dtype=np.int32).reshape(-1, 2)
        del tok
        if not len(ids):
            raise ValueError(f"No tokens: {row['id']}")
        valid = np.flatnonzero(offsets[:, 0] < offsets[:, 1])
        starts, ends = offsets[valid].T
        if (
            not len(valid)
            or (starts[1:] < starts[:-1]).any()
            or (ends[1:] < ends[:-1]).any()
            or (not sentencepiece_offsets and len(valid) != len(ids))
        ):
            raise ValueError(f"Invalid token offsets: {row['id']}")
        if not training_only:
            all_offsets.append(offsets)
        tags = np.zeros(len(ids), dtype=np.int16)
        tags[offsets[:, 0] == offsets[:, 1]] = -100
        technical = len(ids) - len(valid)
        if technical:
            audit["non_text_tokens"] += technical

        def bounds(span, starts=starts, ends=ends):
            return (
                int(np.searchsorted(ends, span["start"], side="right")),
                int(np.searchsorted(starts, span["end"], side="left")),
            )

        for region in row["ignore_regions"]:
            a, b = bounds(region)
            tags[valid[a:b]] = -100
        audit["ignored_tokens"] += int(np.count_nonzero(tags == -100)) - technical
        for entity in sorted(row["entities"], key=lambda e: e["start"]):
            a, b = bounds(entity)
            if a >= b:
                raise ValueError(f"Gold entity has no tokens: {row['id']}")
            if (tags[valid[a:b]] != 0).any():
                raise ValueError(f"Ambiguous token: {row['id']}")
            if (starts[a], ends[b - 1]) != (entity["start"], entity["end"]):
                if not allow_boundary_expansion:
                    raise ValueError(
                        f"Gold boundary is not representable by tokens: {row['id']}"
                    )
                audit["boundary_expanded_entities"] += 1
                audit[f"boundary_expanded:{entity['type']}"] += 1
            tags[valid[a]] = label2id[f"B-{entity['type']}"]
            tags[valid[a + 1 : b]] = label2id[f"I-{entity['type']}"]

        ranges, start = [], 0
        while True:
            end = min(start + capacity, len(ids))
            ranges.append((start, end))
            if end == len(ids):
                break
            start = end - stride
        owners = np.full(len(ids), -1, dtype=np.int32)
        scores = np.full(len(ids), -1, dtype=np.int16)
        for k, (a, b) in enumerate(ranges):
            idx = np.arange(b - a)
            distances = np.minimum(idx, b - a - 1 - idx)
            better = distances > scores[a:b]
            scores[a:b][better] = distances[better]
            owners[a:b][better] = k
        for k, (a, b) in enumerate(ranges):
            owned = owners[a:b] == k
            target = np.full(b - a + 2, -100, dtype=np.int16)
            target[1:-1][owned] = tags[a:b][owned]
            input_ids = np.empty(b - a + 2, dtype=np.int32)
            input_ids[0], input_ids[-1] = tokenizer.cls_token_id, tokenizer.sep_token_id
            input_ids[1:-1] = ids[a:b]
            window = {"doc": doc, "input_ids": input_ids, "labels": target}
            if not training_only:
                positions = np.full(b - a + 2, -1, dtype=np.int32)
                positions[1:-1][owned] = np.arange(a, b)[owned]
                window["positions"] = positions
            windows.append(window)
            audit["positive_windows"] += bool((target > 0).any())
            audit["negative_windows"] += int(
                not (target > 0).any() and (target == 0).any()
            )
            audit["ignored_only_windows"] += not (target >= 0).any()
        audit["tokens"] += len(ids)
        audit["documents"] += 1
        audit["long_documents"] += len(ranges) > 1
        audit["windows"] += len(ranges)
        audit["entities"] += len(row["entities"])
    return windows, all_offsets, dict(audit)


def select_train_windows(windows, negative_ratio, seed):
    """Keep all PII-bearing windows and optionally subsample O-only windows.

    Every document with supervised tokens retains at least one window. Sampling
    is fixed for the run, only uses train and does not change validation or test.
    """
    positive, negative = [], []
    for w in windows:
        tags = np.asarray(w["labels"])
        if (tags > 0).any():
            positive.append(w)
        elif (tags == 0).any():
            negative.append(w)
    if negative_ratio is None:
        return [w for w in windows if np.any(np.asarray(w["labels"]) >= 0)]
    rng = random.Random(seed)
    rng.shuffle(negative)
    covered = {w["doc"] for w in positive}
    mandatory, remaining = [], []
    for w in negative:
        if w["doc"] not in covered:
            mandatory.append(w)
            covered.add(w["doc"])
        else:
            remaining.append(w)
    limit = max(len(mandatory), int(negative_ratio * len(positive)))
    return positive + mandatory + remaining[: max(0, limit - len(mandatory))]


def decode(text, offsets, tags):
    spans = []
    current = None
    for (a, b), tag in zip(offsets, tags, strict=True):
        a, b = int(a), int(b)
        if a >= b:
            continue
        if tag != "O":
            prefix, category = tag.split("-", 1)
            if (
                prefix == "I"
                and current
                and current[2] == category
                and not text[current[1] : a].strip()
            ):
                current = (current[0], b, category)
                continue
        if current:
            spans.append(current)
            current = None
        if tag != "O":
            current = (a, b, category)
    if current:
        spans.append(current)
    return spans


def positions(text, spans):
    return {i for a, b in spans for i in range(a, b) if not text[i].isspace()}


def prf(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def metrics(rows, predictions, classes):
    """Strict typed spans and binary, non-whitespace character masking."""
    typed = {c: Counter() for c in classes}
    chars = Counter()
    complete = total_mentions = correct_docs = ignored_predictions = 0
    for r, prediction in zip(rows, predictions, strict=True):
        text = r["text"]
        ignore = positions(text, [(s["start"], s["end"]) for s in r["ignore_regions"]])
        gold = {(e["start"], e["end"], e["type"]) for e in r["entities"]}
        found = set(prediction)
        fully_ignored = {s for s in found if positions(text, [s[:2]]) <= ignore}
        ignored_predictions += len(fully_ignored)
        found -= fully_ignored
        correct_docs += found == gold
        for key, spans in (
            ("tp", found & gold),
            ("fp", found - gold),
            ("fn", gold - found),
        ):
            for _, _, category in spans:
                typed[category][key] += 1
        g = positions(text, [s[:2] for s in gold]) - ignore
        p = positions(text, [s[:2] for s in found]) - ignore
        chars.update(tp=len(g & p), fp=len(p - g), fn=len(g - p))
        total_mentions += len(gold)
        complete += sum(positions(text, [s[:2]]) <= p for s in gold)
    total = sum(typed.values(), Counter())
    by_type = {
        k: {**prf(c["tp"], c["fp"], c["fn"]), "support": c["tp"] + c["fn"]}
        for k, c in typed.items()
    }
    supported = [m["f1"] for m in by_type.values() if m["support"]]
    return {
        "documents": len(rows),
        "strict_span_micro": prf(total["tp"], total["fp"], total["fn"]),
        "strict_span_macro_f1": sum(supported) / len(supported) if supported else 0.0,
        "by_type": by_type,
        "char_mask": prf(chars["tp"], chars["fp"], chars["fn"]),
        "complete_mentions": complete / total_mentions if total_mentions else 0.0,
        "exact_documents": correct_docs / len(rows),
        "ignored_predictions": ignored_predictions,
    }
