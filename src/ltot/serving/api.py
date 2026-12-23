"""HTTP scoring service: ``uvicorn ltot.serving.api:create_app --factory``."""

import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ltot.data.events import EVENT_TYPES
from ltot.scorer import Scorer

DEFAULT_MODEL_PATH = "artifacts/model.joblib"


class Event(BaseModel):
    """One raw event, using the challenge file's column names in lower case."""

    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=True)

    event_descr: Literal[EVENT_TYPES]  # type: ignore[valid-type]
    days: int = Field(le=0, description="Days relative to the opioid-naive fill, which is day 0.")
    event_attr1: str | None = None
    event_attr2: str | None = None
    event_attr3: str | None = None
    event_attr4: str | None = None
    event_attr5: str | None = None
    event_attr6: str | None = None
    event_attr7: str | None = None
    event_attr8: str | None = None
    event_attr9: str | None = None
    event_attr10: str | None = None
    pay_day_supply_cnt: float | None = Field(None, gt=0, le=365)
    payable_qty: float | None = Field(None, ge=0, le=100_000)
    mme: float | None = Field(None, ge=0, le=10_000)
    drug_type: str | None = None
    specialty: str | None = None


class ScoreRequest(BaseModel):
    """One member's event history."""

    events: list[Event] = Field(min_length=1, max_length=50_000)


class ScoreResponse(BaseModel):
    """The member's risk."""

    score: float = Field(description="Ranking score from 0 to 1. Not a real-world probability.")
    percentile: float = Field(
        description="Percentile among opioid-naive members, assuming day-0 sampling."
    )


def create_app(model_path: Path | None = None) -> FastAPI:
    """Load the model and create the service."""
    scorer = Scorer.load(model_path or Path(os.environ.get("LTOT_MODEL", DEFAULT_MODEL_PATH)))
    app = FastAPI(title="LTOT risk", version="1.0.0")

    @app.exception_handler(RequestValidationError)
    async def explain_without_echo(_: Request, error: RequestValidationError) -> JSONResponse:
        # The default response repeats the input, which would put member data in error logs.
        problems = [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]
        return JSONResponse(status_code=422, content={"detail": problems})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/score")
    def score(request: ScoreRequest) -> ScoreResponse:
        frame = pd.DataFrame([event.model_dump() for event in request.events])
        try:
            result = scorer.score_events(frame.assign(id="member")).iloc[0]
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return ScoreResponse(score=float(result["score"]), percentile=float(result["percentile"]))

    return app
