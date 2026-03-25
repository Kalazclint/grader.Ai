from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval
    retrieval_top_k: int = 6
    max_embedding_batch: int = 100

    # Storage
    chroma_persist_dir: str = "./chroma_db"
    textbook_collection: str = "statistical_sleuth"
    rubric_collection: str = "rubrics"

    # Paths
    data_dir: Path = Path("./data")
    textbook_dir: Path = Path("./data/textbook")
    rubrics_dir: Path = Path("./data/rubrics")
    scripts_dir: Path = Path("./data/scripts")
    ground_truth_dir: Path = Path("./data/ground_truth")
    outputs_dir: Path = Path("./data/outputs")
    embedding_cache_path: Path = Path("./data/embedding_cache.pkl")

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
