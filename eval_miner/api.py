"""FastAPI review queue + one-file HTML page."""

import hmac
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .store import STATUSES, Store

PAGE = (Path(__file__).parent / "review.html").read_text(encoding="utf-8")


class Label(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = Field(default="", max_length=500)

    @property
    def passed(self):
        return self.score >= 3


class Review(BaseModel):
    action: Literal["approve", "edit", "reject"]
    label: Label | None = None
    note: str | None = Field(default=None, max_length=1000)
    reviewer: str | None = Field(default=None, max_length=100)


def create_app(store: Store, token: str | None = None) -> FastAPI:
    """`token` (or EVAL_MINER_REVIEW_TOKEN) protects every write: reviews need `Authorization: Bearer <token>`.
    Reads stay open so the queue can be browsed; the data is already PII-redacted."""
    app = FastAPI(title="eval-miner review queue", version="0.2.0")
    token = token if token is not None else os.environ.get("EVAL_MINER_REVIEW_TOKEN") or None

    def check(authorization: str | None):
        if token and not hmac.compare_digest(authorization or "", f"Bearer {token}"):
            raise HTTPException(401, "missing or wrong review token")

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.get("/api/stats")
    def stats():
        return store.stats()

    @app.get("/api/items")
    def items(
        status: str | None = Query(default="pending"),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        category: str | None = None,
        difficulty: str | None = None,
    ):
        if status and status not in STATUSES:
            raise HTTPException(422, f"status must be one of {STATUSES}")
        # The queue shows least-confident items first; other views group by category.
        order = "confidence" if status == "pending" else "category"
        return store.list(status or None, limit, offset, category, difficulty, order)

    @app.get("/api/metrics")
    def metrics():
        return {"queue": store.stats(), "reviews": store.review_metrics()}

    @app.get("/api/items/{item_id}")
    def item(item_id: str):
        it = store.get(item_id)
        if it is None:
            raise HTTPException(404, "item not found")
        return it

    @app.post("/api/items/{item_id}/review")
    def review(item_id: str, body: Review, authorization: str | None = Header(default=None)):
        check(authorization)
        if body.action == "edit" and body.label is None:
            raise HTTPException(422, "edit requires label")
        label = {"score": body.label.score, "pass": body.label.passed, "reason": body.label.reason} if body.label else None
        it = store.review(item_id, body.action, label, body.note, body.reviewer)
        if it is None:
            raise HTTPException(404, "item not found")
        return it

    return app
