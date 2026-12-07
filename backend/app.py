"""Run with: python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000."""
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .domain import CLASS_IDS, MAX_BYTES, InvalidImage, classify_scores, prepare_image
from .model import ModelRuntime

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = json.loads((ROOT / "dist/conditions.json").read_text())
log = logging.getLogger(__name__)


def create_app(runtime=None):
    @asynccontextmanager
    async def lifespan(app):
        if runtime is None:
            app.state.runtime = await run_in_threadpool(ModelRuntime, Path(os.environ.get("AGRI_MODEL_DIR", str(ROOT / "models"))))
        yield

    application = FastAPI(title="Agri-Smart AI", version="0.1.0", lifespan=lifespan)
    application.state.runtime = runtime
    allowed = [s.strip() for s in os.environ.get("AGRI_ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if s.strip()]
    application.add_middleware(CORSMiddleware, allow_origins=allowed, allow_credentials=False,
                               allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Maize-Confirmed"])

    @application.middleware("http")
    async def private_responses(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/api/health")
    async def health():
        model = application.state.runtime
        return {"service": "agri-smart-ai", "model_ready": bool(model and model.ready),
                "model_version": model.version if model and model.ready else None, "classes": CLASS_IDS}

    @application.get("/api/conditions")
    async def conditions():
        return CONDITIONS

    @application.post("/api/predict")
    async def predict(request: Request):
        if request.headers.get("x-maize-confirmed", "").lower() != "true":
            raise HTTPException(422, "Confirm that the photo shows a maize leaf.")
        content_type = request.headers.get("content-type", "").split(";")[0].lower()
        if content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(415, "Send raw JPG, PNG or WebP image bytes.")
        model = application.state.runtime
        if not model or not model.ready:
            raise HTTPException(503, "No trained model is connected. Use the sample walkthrough while the model is prepared.")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "The image exceeds 10 MB.")
            raw.extend(chunk)
        try:
            image = await run_in_threadpool(prepare_image, bytes(raw))
        except InvalidImage as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            raw.clear()
        if not image.quality_ok:
            return {"mode": "model", "status": "retake", "condition": None, "scores": None,
                    "model_version": model.version, "reason": image.quality_reason}
        try:
            scores = await run_in_threadpool(model.predict, image.pixels)
            return classify_scores(scores, model.version)
        except Exception:
            log.exception("Prediction failed; no disease label returned.")
            return JSONResponse(status_code=500, content={"detail": "The model could not check this image. Try again or seek an extension assessment."})

    application.mount("/", StaticFiles(directory=ROOT / "dist", html=True), name="frontend")
    return application


app = create_app()
