from evaluation.schemas import Entity, EvaluationDocument


def test_known_document_language_is_kept_but_entities_always_use_model(
    make_annotator,
    language_backend,
    tmp_path,
):
    annotator = make_annotator(tmp_path)
    text = "Contact john@example.com.\nAn unrelated paragraph."
    document = EvaluationDocument(
        id="test:1",
        dataset="test",
        text=text,
        languages=["en"],
        language_source="dataset",
        entities=[Entity(start=8, end=24, type="EMAIL")],
    )
    annotator.document(document)
    assert document.languages == ["en"]
    assert language_backend.calls == ["Contact john@example.com."]
    assert document.entities[0].languages == ["zxx"]
    assert document.entities[0].context_languages == ["en"]


def test_missing_document_language_is_detected_and_contexts_are_cached(
    make_annotator,
    language_backend,
    tmp_path,
):
    annotator = make_annotator(tmp_path)
    document = EvaluationDocument(
        id="test:1",
        dataset="test",
        text="Alice met Brian.",
        entities=[Entity(start=0, end=5, type="PERSON"), Entity(start=10, end=15, type="PERSON")],
    )
    annotator.document(document)
    assert document.languages == ["en"]
    assert all(entity.languages == ["en"] for entity in document.entities)
    assert language_backend.calls == [document.text]
    make_annotator(tmp_path).document(document)
    assert len(language_backend.calls) == 1


def test_uncertainty_is_a_language_list_and_nonlinguistic_values_are_zxx(
    make_annotator,
    tmp_path,
):
    annotator = make_annotator(tmp_path)
    assert annotator.languages("Ab", annotator.predict("Ab")) == ["und"]
    assert annotator.languages("123", annotator.predict("123")) == ["zxx"]
    assert annotator.languages(
        "Alice", [{"start": 0, "end": 5, "label": "eng_Latn", "score": 0.1}]
    ) == ["und"]


def test_language_windows_keep_the_first_overlap_prediction_and_the_final_token():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from evaluation.language import MixLIDBackend

    class Probabilities:
        def __getitem__(self, index):
            return self

        def float(self):
            return self

        def softmax(self, dim):
            return self

        def max(self, dim):
            return [0.0, 0.99, 0.99, 0.0], [0, 0, 0, 0]

    class Tokenizer:
        def __call__(self, text, **options):
            assert options["return_overflowing_tokens"] is True
            return {
                "input_ids": [[0, 1, 2, 0], [0, 2, 3, 0]],
                "attention_mask": [[1, 1, 1, 1], [1, 1, 1, 1]],
                "offset_mapping": [
                    [(0, 0), (0, 5), (6, 11), (0, 0)],
                    [(0, 0), (6, 11), (12, 17), (0, 0)],
                ],
                "special_tokens_mask": [[1, 0, 0, 1], [1, 0, 0, 1]],
                "overflow_to_sample_mapping": [0, 0],
            }

    class Model:
        config = SimpleNamespace(id2label={0: "eng_Latn"})

        def __call__(self, **inputs):
            return SimpleNamespace(logits=Probabilities())

    backend = MixLIDBackend.__new__(MixLIDBackend)
    backend.tokenizer = Tokenizer()
    backend.model = Model()
    backend.settings = SimpleNamespace(max_length=16, stride=2)
    backend.torch = SimpleNamespace(inference_mode=nullcontext, tensor=lambda value: value)
    result = backend.predict("Alice Brian Carol")
    assert [(item["start"], item["end"]) for item in result] == [(0, 5), (6, 11), (12, 17)]
