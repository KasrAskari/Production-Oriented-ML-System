import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from model_serving.logger import get_logger
from model_serving.model_loader import load_model
from model_serving.prediction_service import predict
from model_serving.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse)


logger = get_logger()

app = FastAPI(
    title="Breast Cancer Prediction API",
    description="A machine learning API for breast cancer classification.",
    version="1.0.0")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration = time.perf_counter() - start_time

        logger.info(
            "%s %s | Status: %s | Duration: %.4f seconds",
            request.method,
            request.url.path,
            status_code,
            duration)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    error: RequestValidationError,
):
    logger.warning(
        "Request validation failed: %s %s | Errors: %s",
        request.method,
        request.url.path,
        error.errors())

    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation Error",
            "detail": "The request data is invalid."}
    )


@app.exception_handler(ValueError)
async def value_error_handler(
    request: Request,
    error: ValueError
):
    logger.warning(
        "Invalid prediction input: %s",
        str(error))

    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid Input",
            "detail": str(error)}
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    error: Exception):
    
    logger.exception(
        "Unexpected error: %s %s",
        request.method,
        request.url.path)

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred."})


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"])

def health_check():
    try:
        load_model()

        return HealthResponse(
            status="healthy",
            model_loaded=True)

    except Exception as error:
        logger.exception("Health check failed")

        raise HTTPException(
            status_code=503,
            detail="Model is unavailable."
        ) from error


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"])

def make_prediction(request: PredictionRequest):
    logger.info("Prediction request received")

    result = predict(request.features)

    logger.info(
        "Prediction completed | Class: %s",
        result["class_name"])

    return PredictionResponse(**result)