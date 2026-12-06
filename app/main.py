from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from app.api.routes import router

ROOT = Path(__file__).resolve().parent
load_dotenv()
app = FastAPI(title="AI-анализатор встреч", version="1.0.0")
app.include_router(router, prefix="/api")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(ROOT / "templates" / "index.html")


@app.get("/health", tags=["system"])
def health() -> dict:
    import os

    return {"status": "ok", "openai_configured": bool(os.getenv("OPENAI_API_KEY"))}
