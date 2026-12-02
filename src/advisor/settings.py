from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    llm_model_classify: str = "" # 可选：覆盖 config/models.yaml 中的 classify 模型（如 deepseek-chat）
    llm_model_draft: str = ""    # 可选：覆盖 config/models.yaml 中的 draft 模型
    llm_model_reason: str = ""   # 可选：覆盖 config/models.yaml 中的 reason 模型（如 deepseek-reasoner）
    search_provider: str = "auto" # 联网搜索后端：auto / bocha / tavily / deepseek / none
    bocha_api_key: str = ""      # 博查 Web Search API Key（国内直连推荐）
    tavily_api_key: str = ""     # Tavily Search API Key
    decision_base_url: str = ""   # 本地决策小模型（Kev）地址；为空则不启用，路由走大模型
    decision_model: str = "kev-latest"
    decision_api_key: str = "local"
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "advisor"
    config_dir: Path = ROOT / "config"
    reports_dir: Path = ROOT / "reports"
    auth_user: str = ""          # 访问账号密码：设置了密码才启用（对外分享链接时用）
    auth_password: str = ""
    qlib_python: str = ""        # 可选：独立 Qlib 虚拟环境的 python 路径（用于子进程跑真实 pyqlib 回测）
    qlib_data_dir: str = ""      # 可选：Qlib 行情数据目录（如 ~/.qlib/qlib_data/cn_data）


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_yaml(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    path = (config_dir or get_settings().config_dir) / name
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
