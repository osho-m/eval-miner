import json

import pytest
from fastapi.testclient import TestClient

from eval_miner import export, regress
from eval_miner.api import create_app
from eval_miner.cli import main
from eval_miner.store import Store


def _item(i, cluster=0, prompt="What is 1 + 1?", response="1 + 1 = 2."):
    return {"id": f"r{i}", "cluster": cluster, "reason": "representative", "prompt": prompt, "response": response,
            "model": "m", "provider": "p", "status": "ok", "latency_ms": 1.0}


LABEL = {"score": 5, "pass": True, "reason": "ok", "judge": "heuristic-v1"}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "review.db")
    for i in range(3):
        s.upsert(_item(i), LABEL)
    return s


# ---------------------------------------------------------------- store + api

def test_upsert_never_clobbers_human_decision(store):
    store.review("r0", "reject", note="bad")
    store.upsert(_item(0), {**LABEL, "score": 1})
    assert store.get("r0")["status"] == "rejected"
    store.upsert(_item(1), {**LABEL, "score": 4})
    assert store.get("r1")["auto_label"]["score"] == 4


def test_review_actions(store):
    assert store.review("r0", "approve")["final_label"] == LABEL
    edited = store.review("r1", "edit", {"score": 2, "pass": False, "reason": "meh"})
    assert edited["status"] == "edited" and edited["final_label"]["judge"] == "human"
    assert store.review("nope", "approve") is None
    with pytest.raises(ValueError):
        store.review("r2", "edit")
    assert store.stats() == {"pending": 1, "approved": 1, "edited": 1, "rejected": 0, "total": 3}
    assert [i["id"] for i in store.accepted()] == ["r0", "r1"]


def test_api(store):
    c = TestClient(create_app(store))
    assert c.get("/healthz").json() == {"ok": True}
    assert "review queue" in c.get("/").text
    assert len(c.get("/api/items").json()) == 3
    assert c.get("/api/items", params={"status": "bogus"}).status_code == 422
    assert c.get("/api/items/missing").status_code == 404
    assert c.post("/api/items/r0/review", json={"action": "edit"}).status_code == 422
    assert c.post("/api/items/r0/review", json={"action": "edit", "label": {"score": 9}}).status_code == 422
    r = c.post("/api/items/r0/review", json={"action": "edit", "label": {"score": 2, "reason": "wrong"}, "reviewer": "me"})
    assert r.status_code == 200 and r.json()["final_label"] == {"score": 2, "pass": False, "reason": "wrong", "judge": "human"}
    assert c.post("/api/items/missing/review", json={"action": "approve"}).status_code == 404
    assert c.get("/api/stats").json()["edited"] == 1


# ---------------------------------------------------------------- export

def test_export_versions_and_integrity(store, tmp_path):
    ds = tmp_path / "datasets"
    with pytest.raises(ValueError):
        export.export(store.accepted(), ds, 1)
    store.review("r0", "approve")
    m1 = export.export(store.accepted(), ds, 2)
    assert m1["version"] == "v1" and m1["count"] == 1 and m1["cluster_coverage"]["ratio"] == 0.5
    assert export.export(store.accepted(), ds, 2)["unchanged"] is True
    store.review("r1", "approve")
    m2 = export.export(store.accepted(), ds, 2)
    assert m2["version"] == "v2" and m2["previous"] == "v1" and m2["count"] == 2
    rows, m = export.load(ds)
    assert m["version"] == "v2" and [r["id"] for r in rows] == ["r0", "r1"] and rows[0]["reference"] == "1 + 1 = 2."
    assert export.load(ds, "v1")[1]["sha256"] == m1["sha256"]
    (ds / "v1.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        export.load(ds, "v1")


# ---------------------------------------------------------------- regress

def _run(pass_flags, sha="s", run_id="a"):
    res = [{"id": f"r{i}", "cluster": 0, "score": 5 if p else 1, "pass": p, "reason": ""} for i, p in enumerate(pass_flags)]
    return {"run_id": run_id, "dataset_sha256": sha, "results": res, "summary": regress.summarize(res)}


def test_compare_flags_drop_and_flips():
    base, cur = _run([True] * 10), _run([True] * 7 + [False] * 3, run_id="b")
    c = regress.compare(base, cur)
    assert c["regression"] and c["pass_rate"]["drop"] == 0.3 and c["new_failures"] == ["r7", "r8", "r9"]
    assert c["cluster_drops"] == [{"cluster": 0, "before": 1.0, "after": 0.7}]
    assert not regress.compare(base, base)["regression"]
    ok = regress.compare(cur, base)
    assert not ok["regression"] and ok["fixed"] == ["r7", "r8", "r9"]
    with pytest.raises(ValueError):
        regress.compare(base, _run([True], sha="other"))


def test_degrade_is_deterministic_and_breaks_answers():
    row = {"id": "r1", "prompt": "What is 2 + 3?", "reference": "2 + 3 = 5."}
    f = regress.candidate_fn("degrade:1.0")
    assert f(row) == f(row) == "2 + 3 = 12."
    assert regress.candidate_fn("degrade:0.0")(row) == row["reference"]
    assert regress.candidate_fn("degrade:1.0")({**row, "reference": "no digits"}).startswith("I'm sorry")
    with pytest.raises(ValueError):
        regress.candidate_fn("bogus")


# ---------------------------------------------------------------- end to end

def test_cli_end_to_end(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("EVAL_MINER_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("EVAL_MINER_EMBED_MODEL", raising=False)
    d = ["--data-dir", str(tmp_path)]
    assert main([*d, "demo", "-n", "150"]) == 0
    m = json.loads((tmp_path / "datasets" / "v1.manifest.json").read_text())
    assert m["count"] > 0 and m["cluster_coverage"]["ratio"] == 1.0
    assert "@example.com" not in (tmp_path / "datasets" / "v1.jsonl").read_text()
    assert "@example.com" not in (tmp_path / "records.jsonl").read_text()
    # Same candidate again: no regression -> exit 0. Degraded vs replay was flagged inside demo.
    assert main([*d, "regress", "--candidate", "degrade:0.3"]) == 0
    assert main([*d, "regress", "--candidate", "degrade:0.9"]) == 1
    assert len(list((tmp_path / "runs" / "v1").glob("*.json"))) == 4


def test_back_to_back_runs_get_distinct_ids(tmp_path):
    from eval_miner.judge import Judge
    rows = [{"id": "r1", "prompt": "What is 1 + 1?", "reference": "2", "cluster": 0}]
    m = {"version": "v1", "sha256": "s"}
    ids = [regress.run(rows, m, "replay", Judge(), tmp_path)["run_id"] for _ in range(3)]
    assert len(set(ids)) == 3 and ids == sorted(ids)
    assert regress.previous_run(tmp_path, "v1", ids[2])["run_id"] == ids[1]
