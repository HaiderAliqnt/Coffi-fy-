from pydantic import BaseModel, Field


class CoffeeRequest(BaseModel):
    hour: int = Field(..., ge=0, le=23, examples=[9])
    day_of_week: int = Field(..., ge=0, le=6, examples=[1])
    is_weekend: int = Field(..., ge=0, le=1, examples=[0])
    shift_period: str = Field(..., examples=["Morning"])
    cash_type: str = Field(..., examples=["card"])


class CoffeeResponse(BaseModel):
    predicted_coffee: str


class RevenueRequest(BaseModel):
    transaction_count: int = Field(..., ge=0, examples=[18])
    card_ratio: float = Field(..., ge=0.0, le=1.0, examples=[0.4])
    day_of_week: int = Field(..., ge=0, le=6, examples=[2])
    is_rush_hour: int = Field(..., ge=0, le=1, examples=[1])


class RevenueResponse(BaseModel):
    predicted_revenue: float


class SegmentRequest(BaseModel):
    total_visits: int = Field(..., ge=1, examples=[12])
    avg_spend: float = Field(..., ge=0.0, examples=[34.5])
    preferred_hour: int = Field(..., ge=0, le=23, examples=[9])
    unique_drinks: int = Field(..., ge=1, examples=[3])


class SegmentResponse(BaseModel):
    cluster: int
