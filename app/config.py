"""Central settings, loaded from environment / .env."""
from pathlib import Path
from urllib.parse import quote

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    llm_model: str = ""
    llm_triage_model: str = ""
    embedding_model: str = "onnx:all-MiniLM-L6-v2"  # onnx:<ignored> (CPU, no torch) or ollama:<model>
    llm_num_ctx: int = 8192  # Ollama context window (its default of 4096 cuts off our prompt)
    max_steps: int = 15
    max_cost_usd_per_case: float = 0.75
    max_tokens_per_case: int = 60000
    price_in_usd_per_mtok: float = 3.0    # set to your model's input price
    price_out_usd_per_mtok: float = 15.0  # set to your model's output price
    # SQLite for local runs; Postgres in Docker, e.g. postgresql+psycopg://dispatch:{password}@postgres:5432/dispatch
    database_url: str = "sqlite:///data/erp.db"
    database_password_file: str = ""      # Docker secret path; its content replaces {password} in database_url
    carrier_api_url: str = "http://localhost:8001"
    chroma_host: str = "localhost"        # the Chroma server runs in its own container
    chroma_port: int = 8002

    @model_validator(mode="after")
    def _inject_db_password(self):
        if self.database_password_file:
            password = Path(self.database_password_file).read_text().strip()
            self.database_url = self.database_url.replace("{password}", quote(password, safe=""))
        return self


settings = Settings()
