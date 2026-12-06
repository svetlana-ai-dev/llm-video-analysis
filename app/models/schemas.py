from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SpeechMetrics(BaseModel):
    status: Literal["completed", "unavailable", "failed"]
    transcription_model: str | None = None
    transcript: str = ""


class MeetingTask(BaseModel):
    task: str
    assignee: str | None = None
    deadline: str | None = None
    source_quote: str


class MeetingSummaryContent(BaseModel):
    summary_sentences: list[str] = Field(min_length=3, max_length=5)
    decisions: list[str] = Field(default_factory=list)
    tasks: list[MeetingTask] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class MeetingSummaryResult(BaseModel):
    status: Literal["completed", "unavailable", "failed"]
    model: str | None = None
    content: MeetingSummaryContent | None = None
    message: str | None = None
