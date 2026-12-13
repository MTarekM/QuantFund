from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "QuantFund"
    environment: str = "development"
    database_url: str = "sqlite:///./quantfund.db"
    paper_only: bool = True
    max_position_pct: float = 0.05
    max_gross_exposure_pct: float = 0.80
    max_daily_loss_pct: float = 0.02
    max_drawdown_pct: float = 0.10
    max_trade_risk_pct: float = 0.005
    allowed_timeframes: str = "15m,4h,1d"
    markets: str = "EGX,US"
    api_key: str | None = None
    code_version: str = "unknown"
    llm_provider: str = "openai_compatible"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = ""
    llm_timeout_seconds: float = 30.0
    llm_max_completion_tokens: int = 1200

    model_config = SettingsConfigDict(env_prefix="QUANTFUND_", env_file=".env", extra="ignore")


settings = Settings()
