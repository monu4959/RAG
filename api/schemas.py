# api/schemas.py

from pydantic import BaseModel, Field
from typing import Optional


# ----------------------------------------------------------------
# Request Models (what comes IN)
# ----------------------------------------------------------------

class QueryRequest(BaseModel):
    """
    Request body for POST /query
    """
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="The financial research question to answer",
        example="What was Apple's revenue in 2024?"
    )


# ----------------------------------------------------------------
# Response Models (what goes OUT)
# ----------------------------------------------------------------

class ScoresModel(BaseModel):
    """
    Quality scores from the guard agent
    """
    faithfulness: float = 0.0
    relevance: float = 0.0
    completeness: float = 0.0
    clarity: float = 0.0
    overall: float = 0.0
    approved: bool = False
    issues: list[str] = []


class QueryResponse(BaseModel):
    """
    Response body for POST /query
    """
    question: str
    answer: str
    approved: bool
    category: str
    elapsed_seconds: float
    scores: Optional[ScoresModel] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """
    Response body for GET /health
    """
    status: str
    message: str
    agents_loaded: bool


class ErrorResponse(BaseModel):
    """
    Standard error response
    """
    error: str
    detail: str