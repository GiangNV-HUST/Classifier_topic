"""
Pydantic models for API request/response validation.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    """Request body from Social Media system."""

    session_id: str = Field(..., description="ID phiên chat")
    conversation: str = Field(..., min_length=1, description="Nội dung hội thoại")
    callback_url: str = Field(..., description="URL để trả kết quả về Social Media")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Thông tin bổ sung")


class ClassifyResponse(BaseModel):
    """Immediate response after queueing."""

    task_id: str
    session_id: str
    status: str = "queued"


class TopicResult(BaseModel):
    """Single topic prediction result."""

    index: int
    topic: str
    short_name: str
    confidence: float


class ClassifyResult(BaseModel):
    """Result sent back to Social Media via callback."""

    task_id: str
    session_id: str
    status: str  # "success" or "error"
    topics: list[TopicResult] = []
    processing_time_ms: float = 0.0
    error: Optional[str] = None
