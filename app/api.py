"""Serve the trained local artifact. Start with make api from the repository root."""
from functools import lru_cache
import joblib
from fastapi import FastAPI, HTTPException
from uplift.model import decide, Request

app = FastAPI(title="Experimentation & Uplift Lab")


@lru_cache(maxsize=1)
def artifact():
    return joblib.load("artifacts/decision.joblib")


@app.post("/target")
def score(request: Request) -> dict:
    try:
        cfg, bundle = artifact()
    except FileNotFoundError as exc:
        raise HTTPException(503, "Train the model with make train.") from exc
    try:
        return decide(request, bundle, cfg)
    except (KeyError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
