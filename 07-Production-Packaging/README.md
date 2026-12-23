
# 07 — Production Packaging

A production-oriented Machine Learning prediction service built with **FastAPI, PostgreSQL, Redis, Docker, and Docker Compose**.

This project focuses on packaging and deploying an ML inference service using production-oriented software engineering practices, including containerization, environment-based configuration, database persistence, caching, logging, health checks, and error handling.

## Overview

The application exposes a REST API for machine learning predictions. It integrates a pre-trained model with PostgreSQL for prediction history and Redis for caching repeated inference requests.

The entire application stack can be started using Docker Compose.

### Key Features

- RESTful prediction API built with FastAPI
- Pre-trained ML model loading and inference
- PostgreSQL integration using SQLAlchemy
- Redis-based prediction caching with configurable TTL
- Automatic database migrations using Alembic
- Dockerized application deployment
- Multi-container orchestration with Docker Compose
- Environment-based configuration
- Structured application logging
- Input validation and error handling
- Container health checks
- Non-root application container execution
- Persistent storage for PostgreSQL and Redis

## Architecture

```text
                  Client
                    |
                    v
              FastAPI Service
                    |
                    v
             Prediction Service
                    |
             +------+------+
             |             |
             v             v
          Redis         ML Model
          Cache          Inference
             |             |
             |             v
             |         Prediction
             |             |
             +------+------+
                    |
                    v
                PostgreSQL
             Prediction History
```

### Docker Compose Services

| Service  | Technology        | Purpose                         |
| -------- | ----------------- | ------------------------------- |
| API      | FastAPI + Uvicorn | Prediction and health endpoints |
| Database | PostgreSQL 17     | Prediction history persistence  |
| Cache    | Redis 7           | Cached prediction results       |

## Tech Stack

- **Language:** Python 3.12
- **API Framework:** FastAPI
- **ML:** Scikit-learn, Joblib
- **Database:** PostgreSQL 17
- **ORM:** SQLAlchemy
- **Caching:** Redis 7
- **Migrations:** Alembic
- **Containerization:** Docker
- **Orchestration:** Docker Compose
- **Testing:** Pytest, HTTPX

## Project Structure

```text
07-Production-Packaging/
│
├── artifacts/
│   └── model.joblib
│
├── migrations/
│   └── versions/
│
├── src/
│   └── database_caching/
│       ├── api/
│       │   ├── routes.py
│       │   └── schemas.py
│       │
│       ├── services/
│       │   ├── model_loader.py
│       │   └── prediction_service.py
│       │
│       ├── config.py
│       ├── database.py
│       ├── models.py
│       ├── crud.py
│       └── cache.py
│
├── tests/
├── main.py
├── alembic.ini
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .dockerignore
├── .env.example
└── README.md
```

## Getting Started

### Prerequisites

Make sure you have the following installed:

- Python 3.12+
- Docker Desktop
- Docker Compose

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd 07-Production-Packaging
```

### 2. Configure Environment Variables

Create a `.env` file based on the example:

```bash
cp .env.example .env
```

Configure the required values:

```dotenv
POSTGRES_USER=ai_user
POSTGRES_PASSWORD=your_secure_password
POSTGRES_DB=prediction_db
CACHE_TTL=300
```

Use a strong password and never commit your actual `.env` file.

### 3. Build and Start Services

```bash
docker compose up -d --build
```

### 4. Check Container Status

```bash
docker compose ps
```

The API, PostgreSQL, and Redis services should become healthy.

### 5. Access the API

- API Base URL: `http://localhost:8501`
- Swagger UI: `http://localhost:8501/docs`
- Health Check: `http://localhost:8501/health`

## API Endpoints

| Method | Endpoint         | Description                       |
| ------ | ---------------- | --------------------------------- |
| GET    | `/health`      | Application and dependency health |
| POST   | `/predict`     | Generate an ML prediction         |
| GET    | `/predictions` | Retrieve prediction history       |

### Prediction Request

The model expects exactly 30 numerical input features.

Example request:

```json
{
  "features": [
    17.99, 10.38, 122.8, 1001.0, 0.1184,
    0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399,
    0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622,
    0.6656, 0.7119, 0.2654, 0.4601, 0.1189
  ]
}
```

### Prediction Response

```json
{
  "request_id": "example-request-id",
  "prediction": "0",
  "probability": 0.999,
  "cached": false
}
```

The `cached` field indicates whether the response was retrieved from Redis.

**Note:** The example payload and response illustrate the API format. This service is an engineering demonstration, not a medical diagnostic system.

## Caching Strategy

Redis is used to avoid repeated model inference for identical feature inputs.

The caching workflow:

1. Validate the incoming features.
2. Generate a SHA-256-based cache key.
3. Check Redis for an existing result.
4. Return the cached result if available.
5. Otherwise, execute model inference.
6. Persist the prediction in PostgreSQL.
7. Store the result in Redis with a configurable TTL.

Redis is treated as an optional caching layer. If it becomes unavailable, the application can continue performing predictions and storing results in PostgreSQL.

## Database & Migrations

SQLAlchemy manages database operations.

Alembic handles schema migrations automatically when the API container starts.

Prediction history includes:

- Record ID
- Request ID
- Prediction
- Probability
- Creation timestamp

## Testing & Reliability

The project was verified through practical integration and failure-handling checks, including:

- Valid prediction requests
- Invalid feature count validation
- NaN input validation
- Redis cache hit and cache miss
- PostgreSQL prediction persistence
- Prediction execution while Redis is unavailable
- Redis restart and recovery
- Persistent data verification
- Docker container health checks
- Non-root API container execution

## Security & Configuration

- Environment variables are used for runtime configuration.
- `.env` is excluded from Git.
- Docker build context excludes sensitive and unnecessary files.
- The API container runs as a non-root user.
- PostgreSQL and Redis use persistent Docker volumes.
- Database credentials should be configured using secure values.

## Future Improvements

Potential improvements include:

- Automated CI/CD pipeline
- Expanded automated integration tests
- Prometheus metrics and monitoring
- Structured JSON logging
- API authentication and rate limiting
- Production secrets management
- Database connection pool tuning
- Container resource limits
- Kubernetes deployment

## License

Add your preferred license before distributing this project.

---

**Part of the Real-World AI Engineering Project Series.**
