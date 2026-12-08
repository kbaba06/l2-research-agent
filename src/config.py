"""Application configuration via environment variables / .env."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    # USD per million tokens for groq_model, as reported 2026-12-01 (pricingsaas.com);
    # check groq.com/pricing and override via env if it changed.
    price_in_per_m: float = 0.33
    price_out_per_m: float = 0.71

    jina_api_key: str
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_embedding_url: str = "https://api.jina.ai/v1/embeddings"

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "filings_l2"

    tavily_api_key: str = ""

    chunk_size: int = 300  # words
    chunk_overlap: int = 50
    top_k: int = 6

    # Agent stop conditions, reset every user turn
    max_steps: int = 8
    max_tool_calls: int = 12
    max_cost_usd: float = 0.05
    max_reflections: int = 1

    reports_dir: str = "reports"
    logs_dir: str = "logs"

    # Absolute, so the MCP server finds .env from any cwd (e.g. mounted by another project)
    model_config = {
        "env_file": str(Path(__file__).resolve().parent.parent / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
