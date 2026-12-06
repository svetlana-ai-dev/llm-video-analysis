from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import AsyncIterator

import imageio_ffmpeg
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

from app.models.schemas import SpeechMetrics
from app.services.cloud_download import DownloadError, download_video
from app.services.meeting_summary import MeetingSummaryAnalyzer

router = APIRouter()


class CloudVideoInput(BaseModel):
    url: str = Field(min_length=8, max_length=4096)
    known_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


def _event(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def _meeting_events(url: str, known_hash: str | None) -> AsyncIterator[str]:
    """Stream honest stage updates while one short meeting is processed."""
    if not os.getenv("OPENAI_API_KEY"):
        yield _event({"status": "error", "message": "На сервере не настроен ключ для распознавания речи и AI-конспекта."})
        return

    with tempfile.TemporaryDirectory(prefix="meeting_") as workdir:
        folder = Path(workdir)
        try:
            yield _event({"status": "downloading", "message": "Получение файла из облака"})
            downloaded = await asyncio.to_thread(
                download_video,
                url,
                folder,
                int(os.getenv("MAX_CLOUD_MB", "300")) * 1024 * 1024,
            )
            digest = await asyncio.to_thread(_sha256_file, downloaded.path)
            if digest == known_hash:
                yield _event({"status": "duplicate", "sha256": digest})
                return

            yield _event({"status": "transcribing", "message": "Распознавание речи"})
            audio_path = folder / "meeting.mp3"
            command = [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(downloaded.path),
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(audio_path),
            ]
            process = await asyncio.to_thread(
                subprocess.run, command, capture_output=True, text=True, timeout=150
            )
            if process.returncode != 0 or not audio_path.exists() or audio_path.stat().st_size == 0:
                raise ValueError("В видео не найдена пригодная аудиодорожка.")
            if audio_path.stat().st_size > 24 * 1024 * 1024:
                raise ValueError("Аудиодорожка больше лимита распознавания. Для демонстрации возьмите более короткое видео.")

            def transcribe() -> str:
                with audio_path.open("rb") as audio:
                    result = OpenAI(timeout=120, max_retries=1).audio.transcriptions.create(
                        model=os.getenv("OPENAI_TRANSCRIPTION_MODEL", "whisper-1"),
                        file=audio,
                        response_format="text",
                    )
                return str(result).strip()

            transcript = await asyncio.to_thread(transcribe)
            if not transcript:
                raise ValueError("Распознавание завершилось без текста. Проверьте звук в записи.")

            yield _event({"status": "summarizing", "message": "AI-анализ транскрипции"})
            speech = SpeechMetrics(
                status="completed",
                transcription_model=os.getenv("OPENAI_TRANSCRIPTION_MODEL", "whisper-1"),
                transcript=transcript,
            )
            summary = await asyncio.to_thread(MeetingSummaryAnalyzer().generate, speech)
            if summary.status != "completed" or summary.content is None:
                raise ValueError(summary.message or "Не удалось составить конспект.")

            yield _event({
                "status": "done",
                "result": {
                    "filename": downloaded.filename,
                    "sha256": digest,
                    "transcript": transcript,
                    "summary": summary.content.model_dump(mode="json"),
                    "transcription_model": speech.transcription_model,
                    "summary_model": summary.model,
                },
            })
        except DownloadError as exc:
            yield _event({"status": "error", "message": str(exc)})
        except subprocess.TimeoutExpired:
            yield _event({"status": "error", "message": "Не удалось извлечь аудио за отведённое время. Попробуйте укоротить видео."})
        except Exception as exc:
            message = str(exc).strip() or "Не удалось обработать запись. Проверьте ссылку и попробуйте ещё раз."
            if len(message) > 350:
                message = message[:350] + "…"
            yield _event({"status": "error", "message": message})


@router.get("/health")
def api_health() -> dict:
    return {"status": "ok", "openai_configured": bool(os.getenv("OPENAI_API_KEY"))}


@router.post("/analyze-url")
async def analyze_cloud_video(data: CloudVideoInput) -> StreamingResponse:
    return StreamingResponse(
        _meeting_events(data.url.strip(), data.known_hash),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
