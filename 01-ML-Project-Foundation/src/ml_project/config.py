from pathlib import Path
from dataclasses import dataclass


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # Dataset configuration
    test_size: float = 0.2
    random_state: int = 42

    # Model configuration
    model_name: str = "logistic_regression"

    # Directory configuration
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    logs_dir: Path = PROJECT_ROOT / "logs"

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "iris_model.joblib"

    @property
    def log_path(self) -> Path:
        return self.logs_dir / "project.log"


settings = Settings()