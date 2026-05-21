from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o"
    embedding_dim: int = 1536

    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = base_dir / "data"
    ontology_dir: Path = data_dir
    results_dir: Path = base_dir / "results"

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
