from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Literal


class _CONFIG(BaseSettings):
    # SearCrawl Env
    SEARXNG_HOST: str = Field(default="searxng")
    SEARXNG_PORT: int = Field(default=8080)
    SEARXNG_BASE_PATH: str = Field(default="/search")

    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=3000)

    DEFAULT_SEARCH_LIMIT: int = Field(default=10)
    CONTENT_FILTER_THRESHOLD: float = Field(default=0.6)
    WORD_COUNT_THRESHOLD: int = Field(default=10)

    ENABLED_ENGINES: str
    ENABLED_ENGINES: str

    WEB_SEARCH_URL: str = Field(default="http://localhost:3000")
    WEB_SEARCH_ENDPOINT: str = Field(default="/search")

    INFERENCE_TYPE: Literal["api", "native"] = Field(default="api")
    LLM_API_URL: str
    LLM_API_KEY: str
    LLM_API_MODEL_NAME: str


    model_config = SettingsConfigDict(env_file=".env", env_file_encodings="utf-8")


CONFIG = _CONFIG()
