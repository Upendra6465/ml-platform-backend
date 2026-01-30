"""
Application Configuration
Environment-based settings for the ML Platform
"""

from typing import List, Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Application Settings
    APP_NAME: str = "Agent-based ML Platform"
    DEBUG: bool = False
    WORKERS: int = 4
    
    # API Settings
    API_V1_PREFIX: str = "/api/v1"
    ALLOWED_ORIGINS: List[str] = ["*"]
    
    # Database Settings
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ml_platform"
    DATABASE_ECHO: bool = False
    
    # Storage Settings
    UPLOAD_DIR: str = "./data/uploads"
    PROCESSED_DIR: str = "./data/processed"
    MODELS_DIR: str = "./data/models"
    ARTIFACTS_DIR: str = "./data/artifacts"
    
    # MLflow Settings
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_ARTIFACT_ROOT: str = "./mlflow-artifacts"
    MLFLOW_EXPERIMENT_PREFIX: str = "ml_platform"
    
    # Mistral AI Settings
    MISTRAL_API_KEY: str = ""
    MISTRAL_MODEL: str = "mistral-large-latest"
    MISTRAL_TEMPERATURE: float = 0.1
    MISTRAL_MAX_TOKENS: int = 4096
    
    # Agent Settings
    AGENT_TIMEOUT_SECONDS: int = 3600  # 1 hour
    AGENT_MAX_RETRIES: int = 3
    AGENT_RETRY_DELAY_SECONDS: int = 5
    
    # Pipeline Settings
    INTERACTIVE_MODE_TIMEOUT: int = 300  # 5 minutes wait for user input
    DEFAULT_TEST_SIZE: float = 0.2
    DEFAULT_RANDOM_STATE: int = 42
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


settings = get_settings()
