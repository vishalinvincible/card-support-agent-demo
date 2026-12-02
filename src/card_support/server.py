"""FastAPI app. The browser UI is static files. There is no frontend build."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from card_support.config import DEFAULT_THRESHOLD, MAX_UPLOAD_BYTES
from card_support.state import Engine
from card_support.uploads import UploadError

STATIC_DIR = Path(__file__).resolve().parent / "static"


class TriageRequest(BaseModel):
    text: str
    customer_id: str = "ava-rahman"
    threshold: float = DEFAULT_THRESHOLD
    rephrase: bool = False
    engine: str = "auto"
    ollama_model: str | None = None


class ConversationRequest(BaseModel):
    customer_id: str = "ava-rahman"


class SimulateRequest(BaseModel):
    monthly_volume: float = 50_000
    human_cost: float = 12
    auto_cost: float = 0.35
    threshold: float = DEFAULT_THRESHOLD
    dataset: str | None = None


class DatasetRequest(BaseModel):
    dataset: str = Field(pattern="^(banking77|bitext|custom|batch)$")


class BenchmarkRequest(BaseModel):
    dataset: str = Field(pattern="^(banking77|bitext|custom)$")


def create_app(engine: Engine | None = None) -> FastAPI:
    app = FastAPI(title="Card Desk", docs_url="/api/docs")
    app.state.engine = engine or Engine()

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "model": app.state.engine.status()["model_label"]}

    @app.get("/api/bootstrap")
    def bootstrap() -> dict:
        return app.state.engine.bootstrap()

    @app.get("/api/agent")
    def agent_status(
        engine: str = Query("auto"),
        ollama_model: str | None = Query(None),
    ) -> dict:
        return app.state.engine.agent_status(engine, ollama_model)

    @app.post("/api/triage")
    def triage(body: TriageRequest) -> dict:
        return _call(
            lambda: app.state.engine.triage(
                body.text,
                body.customer_id,
                body.threshold,
                body.rephrase,
                body.engine,
                body.ollama_model,
            )
        )

    @app.get("/api/conversation")
    def conversation(customer_id: str = Query(...)) -> dict:
        return _call(lambda: app.state.engine.conversation(customer_id))

    @app.post("/api/conversation/reset")
    def reset_conversation(body: ConversationRequest) -> dict:
        return _call(lambda: app.state.engine.reset_conversation(body.customer_id))

    @app.post("/api/simulate")
    def simulate(body: SimulateRequest) -> dict:
        return _call(
            lambda: app.state.engine.simulate(
                body.monthly_volume,
                body.human_cost,
                body.auto_cost,
                body.threshold,
                body.dataset,
            )
        )

    @app.get("/api/eval")
    def evaluation(
        threshold: float = Query(DEFAULT_THRESHOLD),
        dataset: str | None = Query(None),
    ) -> dict:
        return _call(lambda: app.state.engine.evaluation(threshold, dataset))

    @app.post("/api/dataset")
    def select_dataset(body: DatasetRequest) -> dict:
        return _call(lambda: _select(app.state.engine, body.dataset))

    @app.post("/api/benchmark")
    def select_benchmark(body: BenchmarkRequest) -> dict:
        return _call(lambda: app.state.engine.use_benchmark(body.dataset))

    @app.post("/api/upload/batch")
    async def upload_batch(
        file: UploadFile = File(...),
        threshold: float = Query(DEFAULT_THRESHOLD),
    ) -> dict:
        raw = await _read_file(file)
        return _call(lambda: app.state.engine.upload_batch(file.filename or "upload.csv", raw, threshold))

    @app.post("/api/upload/train")
    async def upload_train(file: UploadFile = File(...)) -> dict:
        raw = await _read_file(file)
        return _call(lambda: app.state.engine.upload_train(file.filename or "labeled.csv", raw))

    @app.post("/api/reset")
    def reset() -> dict:
        return app.state.engine.reset()

    @app.get("/api/upload/scored.csv")
    def scored_csv() -> Response:
        try:
            payload = app.state.engine.scored_csv()
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=payload,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="scored.csv"'},
        )

    @app.get("/api/samples/{kind}.csv")
    def sample_csv(kind: str) -> Response:
        try:
            filename, payload = app.state.engine.sample_file(kind)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=payload,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _select(engine: Engine, dataset: str) -> dict:
    engine.simulate(0, 0, 0, DEFAULT_THRESHOLD, dataset)
    return engine.status()


async def _read_file(file: UploadFile) -> bytes:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 5 MB.")
    return raw


def _call(fn):
    try:
        return fn()
    except UploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


app = create_app()
