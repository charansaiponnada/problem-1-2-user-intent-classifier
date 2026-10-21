"""HTTP API. Start with `python src/main.py serve`, then POST /route {"queries": ["..."]}."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .router import Router

app = FastAPI(title="Video query router")
_router: Router | None = None


def get_router() -> Router:
    global _router
    if _router is None:
        _router = Router()
    return _router


class RouteRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/route")
def route(req: RouteRequest):
    return get_router().route(req.queries)
