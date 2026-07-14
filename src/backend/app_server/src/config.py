from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_debug: bool = False
    app_secret_key: str = "change-me-in-production-32chars"
    app_access_token_expire_minutes: int = 120

    # MySQL
    database_url: str = "mysql+asyncmy://patrol_admin:patrol_pass_2026@localhost:3306/go2_patrol"

    # MongoDB
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_database: str = "go2_patrol"

    # Redis
    redis_url: str = "redis://:redis_pass_2026@localhost:6379/0"

    # JWT
    jwt_secret_key: str = "change-me-jwt-secret-32chars"
    jwt_algorithm: str = "HS256"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
