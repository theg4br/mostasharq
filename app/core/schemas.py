"""Shared Pydantic schemas for API requests, responses, and domain models."""

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ResponseMode(str, Enum):
    """Answer style selection for the 3B model."""

    AUTO = "auto"
    LEGAL_IRAC = "legal_irac"
    EGYPTIAN_COLLOQUIAL = "egyptian_colloquial"


class SourceType(str, Enum):
    """Supported legal citation source categories."""

    CONSTITUTION = "constitution"
    STATUTE = "statute"
    PUBLIC_CASE = "public_case"
    PRIVATE_CASE = "private_case"
    WEB_SEARCH = "web_search"


class Citation(BaseModel):
    """Exact legal text injected directly from Qdrant or Web Search."""

    source_type: SourceType
    title: str
    text: str
    score: float = Field(default=0.0, ge=0.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """A single prior conversation turn for multi-turn chat."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    """Incoming legal query payload for POST /api/v1/chat."""

    query: str = Field(..., min_length=2, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=12)
    mode: ResponseMode = ResponseMode.AUTO
    company_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    allow_web_search: Optional[bool] = Field(
        default=None,
        description=(
            "Allow DuckDuckGo fallback if Qdrant scores fall below threshold. "
            "Defaults to False when company_id is set to protect confidential data, "
            "and True for public queries."
        ),
    )
    max_tokens: Optional[int] = Field(default=None, ge=64, le=2048)

    @model_validator(mode="after")
    def apply_privacy_defaults(self) -> "ChatRequest":
        """Disable external web search by default when company_id is present."""
        if self.allow_web_search is None:
            self.allow_web_search = self.company_id is None
        return self


class ChatMetadata(BaseModel):
    """Metadata event emitted at the beginning of a chat SSE stream."""

    mode: Literal["legal_irac", "egyptian_colloquial"]
    in_scope: bool
    from_cache: bool = False
    used_web_search: bool = False
    company_id: Optional[str] = None
    citation_count: int = 0


class DocumentUploadResponse(BaseModel):
    """Response returned after indexing a private company document."""

    company_id: str
    doc_title: str
    doc_type: str
    chunks_indexed: int
    status: Literal["indexed"] = "indexed"


class HealthDependencyStatus(BaseModel):
    """Readiness status for an individual backing service."""

    status: Literal["ok", "unavailable", "disabled"]
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    app: str
    version: str
    dependencies: Dict[str, HealthDependencyStatus]
