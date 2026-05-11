from pydantic import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "NeuroLite AI"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Security
    SECRET_KEY: str = "super_secret_jwt_key_override_in_prod"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7
    
    # CORS
    BACKEND_CORS_ORIGINS: list[str] = ["http://localhost:3000", "https://neurolite.local"]
    
    # Server limits
    WORKERS: int = 1
    DEBUG: bool = True
    
    # Model
    MODEL_PATH: str = "ai/checkpoints/"
    DEVICE: str = "cuda"

    # Database
    DATABASE_URL: str = "postgresql://user:pass@postgres:5432/neurolite"
    REDIS_URL: str = "redis://redis:6379/0"

    class Config:
        env_file = ".env"

settings = Settings()
