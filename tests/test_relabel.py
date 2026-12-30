import json

import pytest

from data_processing import relabel


def response(indices):
    return json.dumps({"labels": [
        {"index": i, "label": ["framing", "retrieval"][i], "confidence": .9}
        for i in indices
    ]})


def test_indices_and_failed_votes():
    rows = relabel.safe_parse_batch_json(response([1, 0]), 2)
    assert [r["label"] for r in rows] == ["framing", "retrieval"]
    for indices in ([0, 0], [1], []):
        assert relabel.safe_parse_batch_json(response(indices), 2) is None
    with pytest.raises(ValueError):
        relabel.vote_two(None, None)
    with pytest.raises(ValueError):
        relabel.vote_two(rows[0], None)


def test_worker_stops_on_errors_and_rejects_fallback_shards(tmp_path, monkeypatch):
    samples = [{"thinking_seg": ["one", "two"], "thinking_step": [["framing"], ["comparison"]]}]
    params = dict(shard_id=0, idx_range=(0, 1), samples=samples, gpt_key="", deep_key="",
                  gpt_model="a", deep_model="b", cache_path=str(tmp_path / "test.sqlite"),
                  workdir=str(tmp_path), temperature=0, max_retries=1, rps_gpt=5, rps_deep=5)
    monkeypatch.setattr(relabel, "TQDM_AVAILABLE", False)
    monkeypatch.setattr(relabel.time, "sleep", lambda _: None)
    monkeypatch.setattr(relabel, "call_gpt5_with_key", lambda *args: None)
    with pytest.raises(RuntimeError):
        relabel.worker_run_batch(params)
    shard = tmp_path / "shard_0.json"
    assert not shard.exists()
    monkeypatch.setattr(relabel, "call_gpt5_with_key", lambda *args: response([1, 0]))
    monkeypatch.setattr(relabel, "call_deepseek_with_key", lambda *args: response([0, 1]))
    relabel.worker_run_batch(params)
    models = {"openai": "a", "deepseek": "b"}
    args = samples, "list", samples, str(tmp_path), 1, str(tmp_path / "output.json"), models
    relabel.merge_pairs(*args)
    saved = json.loads(shard.read_text())
    assert saved[0]["thinking_step"] == [["framing"], ["retrieval"]]
    saved[0]["judge_votes"] = [[], []]
    shard.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        relabel.worker_run_batch(params)
    with pytest.raises(ValueError):
        relabel.merge_pairs(*args)
    shard.write_text("[]")
    with pytest.raises(ValueError):
        relabel.merge_pairs(*args)
