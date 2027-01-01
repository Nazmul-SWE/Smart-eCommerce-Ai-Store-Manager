"""Module C: Pydantic models for request and response data."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HealthResponse(BaseModel):
    status: str
    data_loaded: bool
    llm_configured: bool


class Product(BaseModel):
    product_id: str
    name: str
    category: str
    price: float
    stock_qty: int


class RecommendRequest(BaseModel):
    # Remove outer spaces first, so "   " counts as empty
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str | None = Field(default=None, min_length=2, max_length=500)
    product_id: str | None = Field(default=None, min_length=2, max_length=20)
    top_k: int = Field(default=5, ge=1, le=20)
    max_price: float | None = Field(default=None, gt=0)
    category: str | None = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def exactly_one_input(self):
        if (self.query is None) == (self.product_id is None):
            raise ValueError("Send either query or product_id, not both.")
        return self


class Recommendation(BaseModel):
    product_id: str
    name: str
    price: float
    similarity_score: float


class RecommendResponse(BaseModel):
    results: list[Recommendation]
    message: str | None = None


class ChatMessage(BaseModel):
    # "system" is not allowed, so a visitor cannot replace our instructions
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=2, max_length=500)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)


class ChatResponse(BaseModel):
    reply: str
    product_ids: list[str]