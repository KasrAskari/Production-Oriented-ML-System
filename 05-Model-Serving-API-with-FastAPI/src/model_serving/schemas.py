from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float] = Field(
        ...,
        description="The 30 input features required by the model.")


class PredictionProbabilities(BaseModel):
    malignant: float
    benign: float


class PredictionResponse(BaseModel):
    prediction: int
    class_name: str
    probabilities: PredictionProbabilities


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool