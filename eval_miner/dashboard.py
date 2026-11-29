"""Streamlit curation dashboard: growth, dataset explorer, review queue, eval runs, reviewers.

Run:  python -m eval_miner --data-dir data dashboard
"""
import argparse
import json
import sys

import altair as alt
import pandas as pd
import streamlit as st

from eval_miner.embed import hashed
from eval_miner.io import read_json, read_jsonl
from eval_miner.pipeline import Paths
from eval_miner.store import Store

# Reference palette (dataviz skill, references/palette.md): validated categorical slots 1-2 and the blue ramp.
AUTO, HUMAN = "#2a78d6", "#eb6834"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
MUTED = "#898781"


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    return ap.parse_args(sys.argv[1:])


st.set_page_config(page_title="eval-miner", layout="wide")
P = Paths(_args().data_dir)
if not P.db.exists():
    st.info(f"No review store in `{P.root}` yet. Run `python -m eval_miner simulate` or `nightly` first.")
    st.stop()
store = Store(P.db)


@st.cache_data(ttl=10)
def load_items(_mtime):
    rows = []
    for it in store.list(limit=10**9):
        lab = it["final_label"] or it["auto_label"]
        rows.append({"id": it["id"], "status": it["status"], "category": it["category"],
                     "difficulty": it["difficulty"], "confidence": it["confidence"], "score": lab["score"],
                     "pass": lab["pass"], "expected_behavior": lab.get("expected_behavior"),
                     "source": "auto" if it["status"] == "auto" else "human",
                     "ts": it["record"].get("ts"), "feature": it["record"].get("feature"),
                     "flags": ", ".join(it["record"].get("flags", []))})
    return pd.DataFrame(rows)


def _axis(title):
    return alt.Axis(title=title, labelColor=MUTED, titleColor=MUTED, gridColor="#e1e0d9", domain=False, ticks=False,
                    labelOverlap=False, labelLimit=200)  # every category keeps its label


items = load_items(P.db.stat().st_mtime)
stats = store.stats()
tab_over, tab_explore, tab_queue, tab_runs, tab_rev = st.tabs(
    ["Overview", "Explorer", f"Review queue ({stats['pending']})", "Eval runs", "Reviewers"])

# ------------------------------------------------------------------ overview
with tab_over:
    hist = pd.DataFrame(list(read_jsonl(P.history)))
    manifests = sorted(P.datasets.glob("v*.manifest.json"), key=lambda f: int(f.name[1:].split(".")[0]))
    latest = read_json(manifests[-1]) if manifests else {}
    accepted = items[items.status.isin(["auto", "approved", "edited"])]
    c = st.columns(5)
    c[0].metric("Test cases", latest.get("count", 0), delta=latest.get("added"))
    c[1].metric("Categories", len(latest.get("categories", {})))
    src = latest.get("label_sources", {})
    c[2].metric("Auto-labeled", src.get("auto", 0))
    c[3].metric("Human-reviewed", src.get("human", 0))
    fresh = latest.get("freshness_30d")
    c[4].metric("Fresh (last 30 days)", f"{fresh:.0%}" if fresh is not None else "n/a")

    if not hist.empty:
        st.subheader("Dataset growth")
        h = hist.dropna(subset=["count"]).copy()
        h["night"] = pd.to_datetime(h["watermark"]).dt.date.astype(str)
        h["auto"] = h["label_sources"].map(lambda d: (d or {}).get("auto", 0))
        h["human"] = h["label_sources"].map(lambda d: (d or {}).get("human", 0))
        long = h.melt(id_vars=["night"], value_vars=["auto", "human"], var_name="label source", value_name="cases")
        chart = alt.Chart(long).mark_area(opacity=0.9, stroke="#fcfcfb", strokeWidth=2).encode(
            x=alt.X("night:O", axis=_axis(None)),
            y=alt.Y("cases:Q", stack=True, axis=_axis("test cases")),
            color=alt.Color("label source:N", scale=alt.Scale(domain=["auto", "human"], range=[AUTO, HUMAN]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["night", "label source", "cases"],
        ).properties(height=260)
        st.altair_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    if not accepted.empty:
        with left:
            st.subheader("Cases per category")
            cat = accepted.groupby("category").size().reset_index(name="cases")
            st.altair_chart(alt.Chart(cat).mark_bar(color=AUTO, cornerRadiusEnd=4, size=14).encode(
                y=alt.Y("category:N", sort="-x", axis=_axis(None)),
                x=alt.X("cases:Q", axis=_axis("cases")),
                tooltip=["category", "cases"]).properties(height=max(200, 26 * len(cat))),
                use_container_width=True)
        with right:
            st.subheader("Coverage: category x difficulty")
            heat = accepted.groupby(["category", "difficulty"]).size().reset_index(name="cases")
            st.altair_chart(alt.Chart(heat).mark_rect(stroke="#fcfcfb", strokeWidth=2).encode(
                x=alt.X("difficulty:N", sort=["simple", "moderate", "hard", "adversarial"], axis=_axis(None)),
                y=alt.Y("category:N", axis=_axis(None)),
                color=alt.Color("cases:Q", scale=alt.Scale(range=SEQ), legend=alt.Legend(title="cases")),
                tooltip=["category", "difficulty", "cases"]).properties(height=max(200, 26 * heat.category.nunique())),
                use_container_width=True)
        st.caption("Sparse cells are where the nightly job spends its labeling budget first.")

# ------------------------------------------------------------------ explorer
with tab_explore:
    if items.empty:
        st.write("No items yet.")
    else:
        f = st.columns(4)
        cats = f[0].multiselect("Category", sorted(items.category.unique()))
        diffs = f[1].multiselect("Difficulty", ["simple", "moderate", "hard", "adversarial"])
        qual = f[2].selectbox("Quality", ["all", "positive (pass)", "negative (fail)"])
        stat = f[3].multiselect("Status", ["auto", "approved", "edited", "pending", "rejected"])
        view = items
        if cats:
            view = view[view.category.isin(cats)]
        if diffs:
            view = view[view.difficulty.isin(diffs)]
        if qual != "all":
            view = view[view["pass"] == qual.startswith("positive")]
        if stat:
            view = view[view.status.isin(stat)]
        st.caption(f"{len(view)} of {len(items)} items")
        st.dataframe(view, use_container_width=True, hide_index=True, height=320)
        pick = st.selectbox("Open item", view.id.tolist()) if not view.empty else None
        if pick:
            it = store.get(pick)
            lab = it["final_label"] or it["auto_label"]
            a, b = st.columns(2)
            a.markdown("**Prompt**")
            a.code(it["record"]["prompt"], language=None)
            a.markdown("**Logged response**")
            a.code(it["record"]["response"] or "(empty)", language=None)
            b.json({k: lab.get(k) for k in ("score", "pass", "confidence", "route", "expected_behavior", "difficulty",
                                            "category", "rubric", "must_contain", "must_not_contain", "reason")})
            note = b.text_input("Annotation", value=it.get("note") or "", key=f"note-{pick}")
            if b.button("Save annotation", key=f"save-{pick}"):
                store.annotate(pick, note)
                st.success("Saved.")

# ------------------------------------------------------------------ review queue
with tab_queue:
    reviewer = st.text_input("Reviewer name", value=st.session_state.get("reviewer", ""), key="reviewer")
    queue = store.list("pending", limit=20, order="confidence")
    if not queue:
        st.success("Queue is empty.")
    accepted_items = store.accepted()
    for it in queue:
        lab = it["auto_label"]
        with st.container(border=True):
            st.markdown(f"`{it['id']}` · **{it['category']}** · {it['difficulty']} · "
                        f"expects *{lab['expected_behavior']}* · confidence **{lab['confidence']:.2f}**")
            a, b = st.columns(2)
            a.code(it["record"]["prompt"], language=None)
            a.code(it["record"]["response"] or "(empty)", language=None)
            b.markdown(f"Auto label: **{'PASS' if lab['pass'] else 'FAIL'}** (score {lab['score']}) - {lab['reason']}")
            b.caption("Votes: " + ", ".join(f"{v['source']}={'pass' if v['pass'] else 'fail'} ({v['weight']:.1f})"
                                            for v in lab["votes"]))
            if accepted_items:  # similar existing cases give the reviewer context
                texts = [x["record"]["prompt"] for x in accepted_items] + [it["record"]["prompt"]]
                vec = hashed(texts)
                sims = vec[:-1] @ vec[-1]
                similar = [(accepted_items[i], sims[i]) for i in sims.argsort()[::-1][:3]]
                b.caption("Similar cases: " + " | ".join(
                    f"{x['record']['prompt'][:50]} ({'pass' if x['final_label']['pass'] else 'fail'}, {s:.2f})"
                    for x, s in similar))
            k = it["id"]
            c1, c2, c3, c4 = b.columns([1, 1, 1, 2])
            score = c3.number_input("Score", 1, 5, int(lab["score"]), key=f"s-{k}")
            why = c4.text_input("Reason", key=f"r-{k}")
            if c1.button("Approve", key=f"a-{k}", type="primary", disabled=not reviewer):
                store.review(k, "approve", reviewer=reviewer)
                st.rerun()
            if c2.button("Reject", key=f"x-{k}", disabled=not reviewer):
                store.review(k, "reject", reviewer=reviewer)
                st.rerun()
            if b.button("Save edited label", key=f"e-{k}", disabled=not reviewer):
                store.review(k, "edit", {"score": score, "pass": score >= 3, "reason": why}, reviewer=reviewer)
                st.rerun()
    if not reviewer:
        st.caption("Enter a reviewer name to enable the buttons (reviews are tracked per person).")

# ------------------------------------------------------------------ eval runs
with tab_runs:
    runs = sorted(P.runs.glob("*/*.json"), key=lambda f: (f.parent.name, f.name)) if P.runs.exists() else []
    if not runs:
        st.write("No eval runs yet. `python -m eval_miner regress --candidate replay`")
    else:
        rows = [json.loads(f.read_text(encoding="utf-8")) for f in runs]
        st.dataframe(pd.DataFrame([{"run": r["run_id"], "dataset": r["dataset"], "candidate": r["candidate"],
                                    "pass_rate": r["summary"]["pass_rate"], "mean_score": r["summary"]["mean_score"],
                                    **{f"m:{k}": v for k, v in r["summary"]["metrics"].items()}} for r in rows]),
                     use_container_width=True, hide_index=True)
        sel = st.selectbox("Breakdown for run", [r["run_id"] for r in rows][::-1])
        r = next(x for x in rows if x["run_id"] == sel)
        for dim in ("category", "difficulty"):
            d = pd.DataFrame([{"group": k, **v} for k, v in r["summary"][dim].items()])
            st.markdown(f"**Pass rate by {dim}**")
            st.altair_chart(alt.Chart(d).mark_bar(color=AUTO, cornerRadiusEnd=4, size=14).encode(
                y=alt.Y("group:N", sort="-x", axis=_axis(None)),
                x=alt.X("pass_rate:Q", scale=alt.Scale(domain=[0, 1]), axis=_axis("pass rate")),
                tooltip=["group", "n", "pass_rate"]).properties(height=max(120, 26 * len(d))),
                use_container_width=True)

# ------------------------------------------------------------------ reviewers
with tab_rev:
    m = store.review_metrics()
    c = st.columns(3)
    c[0].metric("Reviews", m["reviews"])
    hva = m["human_auto_agreement"]
    c[1].metric("Human vs auto agreement", f"{hva:.0%}" if hva is not None else "n/a")
    iaa = m["inter_annotator_agreement"]
    c[2].metric("Inter-annotator agreement", f"{iaa:.0%}" if iaa is not None else "n/a",
                help=f"{m['inter_annotator_pairs']} items labeled by two reviewers")
    if m["by_reviewer"]:
        st.dataframe(pd.DataFrame([{"reviewer": k, "reviews": v} for k, v in m["by_reviewer"].items()]),
                     hide_index=True)
