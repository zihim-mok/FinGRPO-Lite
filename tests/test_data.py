import json
import pytest

from src.data import convert, prepare_splits


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return list("".join(message["content"] for message in messages))


def record(identifier, answer="10%"):
    return {"id": identifier, "pre_text": ["Revenue increased from 100 to 110."],
            "table": [["year", "revenue"], ["2025", "110"]], "post_text": [],
            "qa": {"question": "What was the percentage growth?", "answer": answer,
                   "exe_ans": "0.1", "program": "divide(10, 100)",
                   "gold_inds": {"text_0": "secret evidence label"}}}


def test_conversion_excludes_gold_and_handles_length():
    result, reason = convert(record("a"), FakeTokenizer(), 2048)
    assert reason is None
    encoded = json.dumps(result["prompt"])
    assert "secret evidence label" not in encoded
    assert "divide(10, 100)" not in encoded
    assert "exe_ans" not in encoded and "answer\"" not in encoded
    assert result["answer"] == "10%"
    assert convert(record("a"), FakeTokenizer(), 10)[1] == "over_context_budget"
    assert convert(record("a", "10"), FakeTokenizer(), 2048)[1] == "ambiguous_unit"


def test_split_ids_and_sampling(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "output"
    raw.mkdir()
    for name, ids in (("train.json", ["t1", "t2", "t3"]),
                      ("dev.json", ["v1", "v2"]), ("test.json", ["s1"])):
        (raw / name).write_text(json.dumps([record(i) for i in ids]), encoding="utf-8")
    manifest = prepare_splits(raw, out, FakeTokenizer(), train_size=2, validation_size=1)
    assert manifest["splits"]["train"]["selected_count"] == 2
    assert set(manifest["splits"]["train"]["raw_ids"]) == {"t1", "t2", "t3"}
    assert set(manifest["splits"]["test"]["raw_ids"]) == {"s1"}
    assert manifest["splits"]["train"]["selected_ids"] == prepare_splits(raw, out, FakeTokenizer(), train_size=2, validation_size=1)["splits"]["train"]["selected_ids"]
    (raw / "test.json").write_text(json.dumps([record("t1")]), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        prepare_splits(raw, out, FakeTokenizer(), train_size=2, validation_size=1)
