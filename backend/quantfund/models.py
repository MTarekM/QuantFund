from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Market(StrEnum):
    EGX = "EGX"
    US = "US"


class Timeframe(StrEnum):
    M15 = "15m"
    H4 = "4h"
    D1 = "1d"


class TaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    REVIEW = "awaiting_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"


class AgentTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    objective: str
    assigned_agent: str
    market: Market | None = None
    symbols: list[str] = Field(default_factory=list)
    timeframe: Timeframe | None = None
    status: TaskStatus = TaskStatus.QUEUED
    created_at: datetime = Field(default_factory=utc_now)
    result: dict = Field(default_factory=dict)
    audit: list[dict] = Field(default_factory=list)


class ResearchProposal(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    symbol: str
    market: Market
    timeframe: Timeframe
    strategy: str
    direction: str
    entry: float
    stop: float
    target: float
    confidence: float = Field(ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)
    data_status: str = "unverified"
    status: str = "proposed"
    created_at: datetime = Field(default_factory=utc_now)


class PaperOrder(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    proposal_id: str
    symbol: str
    side: str
    quantity: float
    reference_price: float
    simulated_fill_price: float
    status: str = "simulated_filled"
    paper_only: bool = True
    created_at: datetime = Field(default_factory=utc_now)
