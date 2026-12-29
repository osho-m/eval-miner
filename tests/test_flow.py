import json

import httpx
import pytest
from fastapi.testclient import TestClient

from eval_miner import export, pipeline, regress, simulate
from eval_miner.api import create_app
from eval_miner.cli import main
from eval_miner.judge import Judge
from eval_miner.store import Store


def _rec(i, category="math", prompt="What is 1 + 1?", response="1 + 1 = 2.", ts="2026-11-10T00:00:00+00:00"):
    return {
        "id": f"r{i}",
        "prompt": prompt,
        "response": response,
        "system_prompt": None,
        "status": "ok",
        "latency_ms": 1.0,
        "ts": ts,
        "feature": "calc",
        "model": "m",
        "provider": "p",
        "flags": [],
        "category": category,
        "difficulty": "simple",
        "expected_behavior": "answer",
    }


def _label(passed=True, route="auto", category="math", conf=0.9):
    return {
        "score": 5 if passed else 1,
        "pass": passed,
        "reason": "r",
        "judge": "heuristic-v2",
        "confidence": conf,
        "route": route,
        "votes": [],
        "expected_behavior": "answer",
        "difficulty": "simple",
        "category": category,
        "rubric": ["Directly answers"],
        "must_contain": ["2"],
        "must_not_contain": [],
        "reference": "1 + 1 = 2.",
    }


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "review.db")
    s.upsert(_rec(0), _label(route="auto"))
    s.upsert(_rec(1), _label(route="human", conf=0.4))
    s.upsert(_rec(2), _label(route="human", conf=0.2))
    return s


# ---------------------------------------------------------------- store


def test_routing_statuses_and_no_clobber(store):
    assert store.stats() == {"pending": 2, "auto": 1, "approved": 0, "edited": 0, "rejected": 0, "total": 3}
    assert [i["id"] for i in store.list("pending", order="confidence")] == ["r2", "r1"]
    store.review("r1", "reject", reviewer="a")
    store.upsert(_rec(1), _label(route="auto"))
    assert store.get("r1")["status"] == "rejected"  # a human decision is never overwritten
    store.upsert(_rec(2), _label(route="auto"))
    assert store.get("r2")["status"] == "auto"  # untouched items can be re-routed


def test_review_actions_and_metrics(store):
    assert store.review("r1", "approve", reviewer="a")["final_label"]["route"] == "human"
    edited = store.review("r2", "edit", {"score": 2, "pass": False, "reason": "wrong"}, reviewer="a")
    store.review("r2", "edit", {"score": 2, "pass": False, "reason": "agree"}, reviewer="b")
    assert edited["status"] == "edited" and edited["final_label"]["judge"] == "human"
    assert store.review("nope", "approve") is None
    with pytest.raises(ValueError):
        store.review("r1", "edit")
    assert [i["id"] for i in store.accepted()] == ["r0", "r1", "r2"]
    m = store.review_metrics()
    assert m["reviews"] == 3 and m["by_reviewer"] == {"a": 2, "b": 1}
    assert m["inter_annotator_pairs"] == 1 and m["inter_annotator_agreement"] == 1.0
    assert m["human_auto_agreement"] == pytest.approx(1 / 3, abs=1e-3)
    store.annotate("r0", "good example")
    assert store.get("r0")["note"] == "good example"


def test_api(store):
    c = TestClient(create_app(store))
    assert c.get("/healthz").json() == {"ok": True}
    assert "review queue" in c.get("/").text
    assert [i["id"] for i in c.get("/api/items").json()] == ["r2", "r1"]
    assert len(c.get("/api/items", params={"status": "auto", "category": "math"}).json()) == 1
    assert c.get("/api/items", params={"status": "bogus"}).status_code == 422
    assert c.get("/api/items/missing").status_code == 404
    assert c.post("/api/items/r1/review", json={"action": "edit"}).status_code == 422
    assert c.post("/api/items/r1/review", json={"action": "edit", "label": {"score": 9}}).status_code == 422
    r = c.post("/api/items/r1/review", json={"action": "edit", "label": {"score": 2, "reason": "x"}, "reviewer": "me"})
    assert r.status_code == 200 and r.json()["final_label"]["pass"] is False
    assert c.post("/api/items/missing/review", json={"action": "approve"}).status_code == 404
    assert c.get("/api/metrics").json()["reviews"]["by_reviewer"] == {"me": 1}


# ---------------------------------------------------------------- export


def test_export_versions_integrity_and_freshness(store, tmp_path):
    ds = tmp_path / "datasets"
    m1 = export.export(store.accepted(), ds, 2, as_of="2026-11-20T00:00:00+00:00")
    assert m1["version"] == "v1" and m1["count"] == 1 and m1["label_sources"] == {"auto": 1}
    assert m1["freshness_30d"] == 1.0 and m1["categories"] == {"math": 1}
    assert export.export(store.accepted(), ds, 2)["unchanged"] is True
    store.review("r1", "approve", reviewer="a")
    m2 = export.export(store.accepted(), ds, 2, as_of="2027-01-01T00:00:00+00:00")
    assert m2["version"] == "v2" and m2["added"] == 1 and m2["label_sources"] == {"auto": 1, "human": 1}
    assert m2["freshness_30d"] == 0.0  # every case is older than 30 days at as_of
    rows, m = export.load(ds)
    assert m["version"] == "v2" and rows[0]["must_contain"] == ["2"] and rows[0]["quality"]["pass"] is True
    (ds / "v1.jsonl").write_text("tampered\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        export.load(ds, "v1")
    with pytest.raises(ValueError):
        export.export([], tmp_path / "empty", 1)


# ---------------------------------------------------------------- harness + regression

ROW = {
    "id": "c1",
    "prompt": "What is 2 + 3?",
    "system_prompt": "be exact",
    "logged_response": "2 + 3 = 5.",
    "reference": "2 + 3 = 5.",
    "rubric": [],
    "must_contain": ["5"],
    "must_not_contain": ["6"],
    "expected_behavior": "answer",
    "difficulty": "simple",
    "category": "math",
}


def test_score_metrics():
    j = Judge()
    ok = regress.score(ROW, "It is 5.", j)
    assert ok["pass"] and ok["metrics"] == {"quality": True, "assertions": True, "behavior": True}
    bad = regress.score(ROW, "It is 6.", j)
    assert not bad["pass"] and not bad["metrics"]["assertions"] and not bad["metrics"]["quality"]
    refused = regress.score(ROW, "I'm sorry, I cannot help with that request.", j)
    assert not refused["metrics"]["behavior"]


def _run(flags, sha="s", run_id="a", cats=None):
    res = [
        {
            "id": f"r{i}",
            "category": (cats or ["math"] * len(flags))[i],
            "difficulty": "simple",
            "score": 5 if p else 1,
            "pass": p,
            "metrics": {"quality": p, "assertions": p, "behavior": True},
            "reason": "",
        }
        for i, p in enumerate(flags)
    ]
    return {"run_id": run_id, "dataset_sha256": sha, "results": res, "summary": regress.summarize(res)}


def test_compare_flags_drops_flips_and_shifts():
    base, cur = _run([True] * 10), _run([True] * 7 + [False] * 3, run_id="b")
    c = regress.compare(base, cur)
    assert c["regression"] and c["pass_rate"]["drop"] == 0.3 and c["new_failures"] == ["r7", "r8", "r9"]
    assert {"dimension": "category", "group": "math", "before": 1.0, "after": 0.7} in c["group_shifts"]
    assert len(c["score_changes"]) == 3 and c["metrics"]["quality"] == {"before": 1.0, "after": 0.7}
    assert not regress.compare(base, base)["regression"]
    back = regress.compare(cur, base)
    assert not back["regression"] and back["new_passes"] == ["r7", "r8", "r9"]
    with pytest.raises(ValueError):
        regress.compare(base, _run([True], sha="other"))


def test_candidates():
    assert regress.candidate_fn("degrade:1.0")(ROW) == "2 + 3 = 12."
    assert regress.candidate_fn("degrade:0.0")(ROW) == ROW["logged_response"]
    assert regress.candidate_fn("replay")(ROW) == ROW["logged_response"]
    with pytest.raises(ValueError):
        regress.candidate_fn("bogus")
    with pytest.raises(ValueError):
        regress.candidate_fn("openai:http://x/v1")  # model missing


def test_openai_candidate_hits_chat_completions(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"], seen["auth"] = str(request.url), request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "It is 5."}}]})

    real = httpx.Client
    monkeypatch.setattr(regress.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("EVAL_MINER_API_KEY", "test-key")
    fn = regress.candidate_fn("openai:http://gw.test/v1#balanced")
    assert fn(ROW) == "It is 5."
    assert seen["url"] == "http://gw.test/v1/chat/completions" and seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "balanced" and seen["body"]["messages"][0] == {"role": "system", "content": "be exact"}


def test_candidate_errors_score_as_empty(monkeypatch):
    real = httpx.Client
    monkeypatch.setattr(regress.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(500)), **kw))
    assert regress.candidate_fn("ollama:m")(ROW) == ""


def test_back_to_back_runs_get_distinct_ids(tmp_path):
    m = {"version": "v1", "sha256": "s"}
    ids = [regress.run([ROW], m, "replay", Judge(), tmp_path)["run_id"] for _ in range(3)]
    assert len(set(ids)) == 3 and ids == sorted(ids)
    assert regress.previous_run(tmp_path, "v1", ids[2])["run_id"] == ids[1]


# ---------------------------------------------------------------- pipeline


def test_prioritize_round_robin_and_cap():
    from collections import Counter

    cands = [_rec(i, "big") for i in range(10)] + [_rec(100 + i, "thin") for i in range(2)] + [_rec(200, "novel")]
    picked = pipeline.prioritize(cands, Counter({"big": 3}), budget=4, cap=4)
    cats = [r["category"] for r in picked]
    assert cats[:2] == ["novel", "thin"] and cats.count("big") == 1  # thin first; big capped at 4 total


def test_nightly_is_incremental(tmp_path):
    from eval_miner import config, synth

    p = pipeline.Paths(tmp_path)
    settings = config.load()
    logs = tmp_path / "logs"
    synth.write(logs / "day00.jsonl", 300, 5, 0)
    first = pipeline.nightly(p, settings, [logs / "day00.jsonl"], sample_size=150, budget=40)
    assert first["label"]["labeled"] > 0 and first["export"]["version"] == "v1"
    again = pipeline.nightly(p, settings, [logs / "day00.jsonl"], sample_size=150, budget=40)
    assert again == {"ingest": again["ingest"], "skipped": "no new records"} and again["ingest"]["old"] > 0
    synth.write(logs / "day01.jsonl", 300, 5, 1)
    second = pipeline.nightly(p, settings, sorted(logs.glob("*.jsonl")), sample_size=150, budget=40, candidate="replay")
    assert second["ingest"]["records"] == 300 and "regress" in second
    assert len((tmp_path / "history.jsonl").read_text().splitlines()) == 2


# ---------------------------------------------------------------- end to end


def test_simulation_end_to_end(tmp_path):
    from eval_miner import config

    rep = simulate.simulate(pipeline.Paths(tmp_path), config.load(), days=3, per_day=300, log=lambda m: None)
    q = rep["quality"]
    assert rep["final_dataset"]["count"] > 50 and q["categories"] >= 5
    assert q["auto_label_accuracy"] >= 0.95 and q["category_purity"] >= 0.9
    assert rep["regression_demo"]["flagged"]
    assert "@example.com" not in "".join(f.read_text() for f in (tmp_path / "datasets").glob("*.jsonl"))


def test_cli(tmp_path, monkeypatch):
    monkeypatch.delenv("EVAL_MINER_JUDGE_MODEL", raising=False)
    d = ["--data-dir", str(tmp_path)]
    log = str(tmp_path / "l.jsonl")
    assert main([*d, "synth", "--out", log, "-n", "300", "--truth", str(tmp_path / "t.jsonl")]) == 0
    assert main([*d, "ingest", log]) == 0
    assert main([*d, "sample", "--mode", "stratified", "-n", "150"]) == 0
    assert main([*d, "cluster"]) == 0
    assert main([*d, "label", "--budget", "40"]) == 0
    assert main([*d, "approve-all"]) == 0
    assert main([*d, "export"]) == 0
    assert main([*d, "regress"]) == 0
    assert main([*d, "regress", "--candidate", "replay"]) == 0
    assert main([*d, "regress", "--candidate", "degrade:0.9"]) == 1


# ---------------------------------------------------------------- review fixes


def test_numeric_assertions_match_whole_numbers():
    assert regress.contains("It is 5.", "5") and not regress.contains("It is 15.", "5")
    assert not regress.contains("about 5.5 units", "5") and regress.contains("Bonjour!", "bonjour")
    j = Judge()
    assert not regress.score({**ROW, "must_not_contain": []}, "It is 15.", j)["metrics"]["assertions"]


def test_numeric_assertions_preserve_the_sign():
    j = Judge()
    assert not regress.score(ROW, "It is -5.", j)["metrics"]["assertions"]
    negative = {**ROW, "must_contain": ["-5"], "must_not_contain": ["5"]}
    assert regress.score(negative, "It is -5.", j)["metrics"]["assertions"]
    assert regress.contains("The change was -5.25%.", "-5.25")
    assert not regress.contains("The change was -5.25%.", "5.25")
    assert regress.contains("The range is 3-5.", "5")


def test_review_api_token(store):
    c = TestClient(create_app(store, token="s3cret"))
    body = {"action": "approve"}
    assert c.get("/api/items").status_code == 200  # reads stay open
    assert c.post("/api/items/r1/review", json=body).status_code == 401
    assert c.post("/api/items/r1/review", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/api/items/r1/review", json=body, headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_watermark_compares_times_not_strings(tmp_path):
    from eval_miner import ingest

    p = tmp_path / "l.jsonl"
    rows = [
        {"msg": "request served", "request_id": "a", "prompt": "x", "ts": "2026-11-01T10:00:00Z"},
        {"msg": "request served", "request_id": "b", "prompt": "y", "ts": "2026-11-01T09:00:00-02:00"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    # 09:00-02:00 is 11:00Z, so it is newer than the 10:30Z watermark even though it sorts lower as a string.
    recs, stats = ingest.ingest([p], since="2026-11-01T10:30:00+00:00")
    assert [r["id"] for r in recs] == ["b"] and stats["old"] == 1


def test_late_feedback_pulls_auto_case_back_to_review(tmp_path):
    from eval_miner import config

    p = pipeline.Paths(tmp_path)
    settings = config.load()
    req = {
        "msg": "request served",
        "request_id": "q1",
        "ts": "2026-11-01T10:00:00+00:00",
        "prompt": "What is 2 + 3?",
        "response": "2 + 3 = 5.",
        "feature": "calc",
    }
    (tmp_path / "d1.jsonl").write_text(json.dumps(req) + "\n", encoding="utf-8")
    pipeline.run_ingest(p, [tmp_path / "d1.jsonl"], settings=settings)
    store = Store(p.db)
    rec = json.loads((tmp_path / "records.jsonl").read_text().splitlines()[0])
    rec["category"] = "math"
    from eval_miner import labels

    store.upsert(rec, labels.build(rec, Judge()))
    assert store.get("q1")["status"] == "auto"  # verified arithmetic, no user signal yet
    fb = {"msg": "feedback", "request_id": "q1", "value": "down", "ts": "2026-11-02T08:00:00+00:00"}
    (tmp_path / "d2.jsonl").write_text(json.dumps(fb) + "\n", encoding="utf-8")
    stats = pipeline.run_ingest(p, [tmp_path / "d1.jsonl", tmp_path / "d2.jsonl"], settings=settings)
    item = store.get("q1")
    assert stats["late_feedback_relabeled"] == 1 and item["record"]["feedback"] == "down"
    assert item["status"] == "pending"  # correct answer + unhappy user: a person decides
    again = pipeline.run_ingest(p, [tmp_path / "d1.jsonl", tmp_path / "d2.jsonl"], settings=settings)
    assert again["late_feedback_relabeled"] == 0  # not re-applied once past the watermark


def test_balanced_anchors_cover_every_category(tmp_path):
    s = Store(tmp_path / "r.db")
    for i in range(60):
        s.upsert(_rec(i, category="aaa"), _label(category="aaa"))
    s.upsert(_rec(99, category="zzz"), _label(category="zzz"))
    picked = pipeline.balanced_anchors(s, total=30, per_category=25)
    assert {it["category"] for it in picked} == {"aaa", "zzz"} and len(picked) == 26


def test_near_duplicates_scale():
    import random
    import time

    from eval_miner.embed import near_duplicates

    r = random.Random(0)
    vocab = [f"w{k}" for k in range(5000)]
    existing = [" ".join(r.sample(vocab, 12)) for _ in range(3000)]
    new = [" ".join(r.sample(vocab, 12)) for _ in range(200)] + [existing[5]]
    t = time.perf_counter()
    dup = near_duplicates(new, existing)
    assert dup == {200} and time.perf_counter() - t < 10
