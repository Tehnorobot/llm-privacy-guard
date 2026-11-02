import pytest

from evaluation.storage import append_jsonl, journal


def test_only_unfinished_final_journal_write_is_recovered(tmp_path):
    path = tmp_path / "responses.jsonl"
    append_jsonl(path, {"id": "one", "response": "Complete"})
    with path.open("ab") as target:
        target.write(b'{"id":"two","response":')
    assert journal(path) == {"one": {"id": "one", "response": "Complete"}}
    assert path.read_bytes().endswith(b"\n")


def test_complete_corrupt_journal_record_is_not_discarded(tmp_path):
    path = tmp_path / "responses.jsonl"
    path.write_text("not JSON\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        journal(path)
