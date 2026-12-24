import unittest

import torch
from transformers import (
    BertConfig,
    BertForTokenClassification,
    DataCollatorForTokenClassification,
)

from ner import decode, encode, encode_compact, metrics, select_train_windows
from train import batches, infer, load_tokenizer, train_group


class NERTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = load_tokenizer()
        cls.labels = ["O", "B-PERSON", "I-PERSON", "B-PHONE", "I-PHONE"]

    def test_expanded_boundary_does_not_change_gold(self):
        rows = [
            {
                "id": "test:partial",
                "text": "123456789",
                "entities": [{"start": 1, "end": 9, "type": "PHONE"}],
                "ignore_regions": [],
            }
        ]
        with self.assertRaisesRegex(ValueError, "Gold boundary"):
            encode(rows, self.tokenizer, self.labels, 16, 4)
        windows, offsets, audit = encode(
            rows, self.tokenizer, self.labels, 16, 4, allow_boundary_expansion=True
        )
        self.assertEqual(audit["boundary_expanded_entities"], 1)
        tags = [self.labels[y] for y in windows[0]["labels"] if y >= 0]
        predicted = decode(rows[0]["text"], offsets[0], tags)
        self.assertEqual(predicted, [(0, 9, "PHONE")])
        self.assertEqual(rows[0]["entities"][0]["start"], 1)
        result = metrics(rows, [predicted], ["PERSON", "PHONE"])
        self.assertEqual(result["char_mask"]["fp"], 1)
        self.assertEqual(result["char_mask"]["fn"], 0)
        self.assertEqual(result["strict_span_micro"]["tp"], 0)

    def test_windows_and_gold(self):
        text = "Слово " * 22 + "Иван Петров " + "слово " * 23 + "Секрет"
        start = text.index("Иван")
        ignored = text.index("Секрет")
        rows = [
            {
                "id": "test:1",
                "text": text,
                "entities": [{"start": start, "end": start + 11, "type": "PERSON"}],
                "ignore_regions": [{"start": ignored, "end": len(text)}],
            }
        ]
        windows, offsets, audit = encode(rows, self.tokenizer, self.labels, 16, 5)
        compact, compact_offsets, _ = encode_compact(
            rows, self.tokenizer, self.labels, 16, 5
        )
        self.assertEqual(len(windows), len(compact))
        self.assertEqual(offsets[0], [tuple(o) for o in compact_offsets[0].tolist()])
        for w, c in zip(windows, compact, strict=True):
            for key in ("input_ids", "positions", "labels"):
                self.assertEqual(w[key], c[key].tolist())
        self.assertGreater(audit["windows"], 1)
        tags = [None] * len(offsets[0])
        for w in windows:
            for pos, original in zip(w["positions"], w["labels"], strict=True):
                if pos >= 0:
                    self.assertIsNone(tags[pos])
                    tags[pos] = "O" if original == -100 else self.labels[original]
                    if offsets[0][pos][0] >= ignored:
                        self.assertEqual(original, -100)
        self.assertTrue(all(t is not None for t in tags))
        self.assertEqual(
            decode(text, offsets[0], tags), [(start, start + 11, "PERSON")]
        )

    def test_negative_selection_preserves_positive_and_documents(self):
        windows = [
            {"doc": 0, "labels": [-100, 1, 0, -100]},
            {"doc": 0, "labels": [-100, 0, 0, -100]},
            {"doc": 1, "labels": [-100, 0, -100]},
            {"doc": 1, "labels": [-100, 0, 0, 0, -100]},
            {"doc": 2, "labels": [-100, 1, 2, -100]},
            {"doc": 2, "labels": [-100, -100]},
        ]
        result = select_train_windows(windows, 0, 42)
        self.assertEqual(len(result), 3)
        self.assertEqual({w["doc"] for w in result}, {0, 1, 2})
        self.assertIn(windows[0], result)
        self.assertIn(windows[4], result)
        self.assertEqual(result, select_train_windows(windows, 0, 42))
        self.assertEqual(len(select_train_windows(windows, None, 42)), 5)

    def test_sentencepiece_marker_is_context_only(self):
        try:
            tokenizer = load_tokenizer("FacebookAI/xlm-roberta-base")
        except OSError:
            self.skipTest("XLM-RoBERTa tokenizer not cached")
        text = "Иван Петров ☃"
        rows = [
            {
                "id": "test:sentencepiece",
                "text": text,
                "entities": [
                    {"start": 0, "end": 11, "type": "PERSON"},
                    {"start": 12, "end": 13, "type": "PHONE"},
                ],
                "ignore_regions": [],
            }
        ]
        windows, offsets, audit = encode(
            rows, tokenizer, self.labels, 16, 4, sentencepiece_offsets=True
        )
        self.assertEqual(audit["non_text_tokens"], 1)
        compact, compact_offsets, _ = encode_compact(
            rows, tokenizer, self.labels, 16, 4, sentencepiece_offsets=True
        )
        self.assertEqual(offsets[0], [tuple(o) for o in compact_offsets[0].tolist()])
        for w, c in zip(windows, compact, strict=True):
            for key in ("input_ids", "positions", "labels"):
                self.assertEqual(w[key], c[key].tolist())
        tags = [None] * len(offsets[0])
        for window in windows:
            for pos, gold in zip(window["positions"], window["labels"], strict=True):
                if pos >= 0:
                    # Inference may predict anything on the marker: decoder ignores it.
                    tags[pos] = "B-PERSON" if gold == -100 else self.labels[gold]
        self.assertEqual(
            decode(text, offsets[0], tags), [(0, 11, "PERSON"), (12, 13, "PHONE")]
        )

    def test_sentencepiece_normalization_overlap(self):
        try:
            tokenizer = load_tokenizer("FacebookAI/xlm-roberta-base")
        except OSError:
            self.skipTest("XLM-RoBERTa tokenizer not cached")
        rows = [
            {
                "id": "test:normalization",
                "text": "Текст .05…",
                "entities": [{"start": 6, "end": 10, "type": "PHONE"}],
                "ignore_regions": [],
            }
        ]
        regular, offsets, _ = encode(
            rows, tokenizer, self.labels, 16, 4, sentencepiece_offsets=True
        )
        compact, compact_offsets, _ = encode_compact(
            rows, tokenizer, self.labels, 16, 4, sentencepiece_offsets=True
        )
        self.assertEqual(offsets[0], [tuple(o) for o in compact_offsets[0].tolist()])
        self.assertEqual(regular[0]["labels"], compact[0]["labels"].tolist())
        tags = [self.labels[y] if y >= 0 else "O" for y in regular[0]["labels"][1:-1]]
        self.assertEqual(decode(rows[0]["text"], offsets[0], tags), [(6, 10, "PHONE")])

    def test_metrics_and_ignore(self):
        row = {
            "text": "Иван 1234 9999",
            "entities": [{"start": 0, "end": 4, "type": "PERSON"}],
            "ignore_regions": [{"start": 5, "end": 9}],
        }
        result = metrics(
            [row], [[(0, 4, "PHONE"), (5, 9, "PHONE")]], ["PERSON", "PHONE"]
        )
        self.assertEqual(result["strict_span_micro"]["f1"], 0.0)
        self.assertEqual(result["char_mask"]["f1"], 1.0)
        self.assertEqual(result["ignored_predictions"], 1)
        self.assertEqual(result["by_type"]["PERSON"]["fn"], 1)
        result = metrics(
            [row], [[(0, 4, "PERSON"), (10, 14, "PHONE")]], ["PERSON", "PHONE"]
        )
        self.assertEqual(result["strict_span_micro"]["fp"], 1)
        self.assertEqual(result["char_mask"]["fp"], 4)

    def test_tiny_model_train_and_infer(self):
        # A randomly initialized tiny BERT, NOT training on project data or RuBERT weights.
        rows = [
            {
                "id": "test:1",
                "text": "Иван Петров",
                "entities": [{"start": 0, "end": 11, "type": "PERSON"}],
                "ignore_regions": [],
            },
            {
                "id": "test:2",
                "text": "Текст без имени",
                "entities": [],
                "ignore_regions": [],
            },
        ]
        encoded = encode_compact(rows, self.tokenizer, self.labels, 16, 4)
        # Full token vocabulary, but tiny hidden size and only one transformer layer.
        model = BertForTokenClassification(
            BertConfig(
                vocab_size=len(self.tokenizer),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                num_labels=len(self.labels),
            )
        )
        collator = DataCollatorForTokenClassification(
            self.tokenizer, pad_to_multiple_of=8
        )
        model.train()
        loss, count = train_group(
            model, batches(encoded[0], 1, 42), collator, torch.device("cpu")
        )
        self.assertGreater(count, 0)
        self.assertGreater(loss, 0)
        self.assertIsNotNone(model.classifier.weight.grad)
        result, spans = infer(
            model, self.tokenizer, encoded, rows, self.labels, "cpu", 2
        )
        self.assertEqual(result["documents"], 2)
        self.assertEqual(len(spans), 2)


if __name__ == "__main__":
    unittest.main()
