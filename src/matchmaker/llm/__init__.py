"""可替换的模型接入层。"""

from matchmaker.llm.base import ChatMessage, ChatModel, EmbeddingModel, LLMOutputError, chat_json, parse_json_object
from matchmaker.llm.fake import FakeChatModel, FakeEmbeddingModel
from matchmaker.llm.registry import DEFAULT_MODELS_PATH, get_chat_model, get_embedding_model

__all__ = [
    "ChatMessage", "ChatModel", "EmbeddingModel", "LLMOutputError", "chat_json", "parse_json_object",
    "FakeChatModel", "FakeEmbeddingModel", "DEFAULT_MODELS_PATH", "get_chat_model", "get_embedding_model",
]
