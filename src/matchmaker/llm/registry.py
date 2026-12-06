"""按名字从 config/models.yaml 取模型。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from matchmaker.llm.base import ChatModel, EmbeddingModel
from matchmaker.llm.fake import FakeChatModel, FakeEmbeddingModel
from matchmaker.llm.openai_compat import OpenAICompatChatModel, OpenAICompatEmbeddingModel
from matchmaker.paths import CONFIG_DIR

DEFAULT_MODELS_PATH = CONFIG_DIR / "models.yaml"

_COMPAT_KEYS = ("base_url", "model", "api_key_env")


def _entry(kind: str, name: str, path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    section = raw.get(kind) or {}
    if name not in section:
        raise KeyError(f"{path} 的 {kind} 里没有名为 {name!r} 的模型")
    entry = dict(section[name] or {})
    if entry.get("provider") == "openai_compat":
        missing = [k for k in _COMPAT_KEYS if not entry.get(k)]
        if missing:
            raise ValueError(f"模型 {name} 缺少配置项：{', '.join(missing)}")
    return entry


def get_chat_model(name: str, path: Path = DEFAULT_MODELS_PATH, *, require_profile_data: bool = False) -> ChatModel:
    entry = _entry("chat", name, path)
    allowed = entry.get("allow_profile_data", False)
    if not isinstance(allowed, bool):
        raise ValueError(f"模型 {name} 的 allow_profile_data 必须是布尔值")
    if require_profile_data and not allowed:
        raise ValueError(f"模型 {name} 必须设置 allow_profile_data: true 才能用于精排")
    provider = entry.get("provider")
    if provider == "fake":
        # 假模型没有预设回复；测试里需要回复时直接构造 FakeChatModel
        return FakeChatModel([], name=name, allow_profile_data=allowed)
    if provider == "openai_compat":
        return OpenAICompatChatModel(name=name, allow_profile_data=allowed, **{k: entry[k] for k in _COMPAT_KEYS})
    raise ValueError(f"模型 {name} 的 provider {provider!r} 不受支持")


def get_embedding_model(name: str, path: Path = DEFAULT_MODELS_PATH) -> EmbeddingModel:
    entry = _entry("embedding", name, path)
    provider = entry.get("provider")
    if provider == "fake":
        return FakeEmbeddingModel(dim=int(entry.get("dim", 16)), name=name)
    if provider == "openai_compat":
        return OpenAICompatEmbeddingModel(name=name, **{k: entry[k] for k in _COMPAT_KEYS})
    raise ValueError(f"模型 {name} 的 provider {provider!r} 不受支持")
