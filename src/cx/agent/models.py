"""Chat models by name, so the same agent runs on a free local model during
development and on a hosted model for evaluation runs (step 6)."""

from langchain_core.language_models import BaseChatModel

# The Instruct fine-tune: Ollama's plain "qwen3:4b" tag is the Thinking one, which
# reasons at length even with thinking off (3,888 tokens to say "hi", measured).
DEFAULT_MODEL = "ollama:qwen3:4b-instruct"


def make_chat_model(spec: str = DEFAULT_MODEL, context_tokens: int = 16384) -> BaseChatModel:
    provider, _, name = spec.partition(":")
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=name,
            temperature=0,
            num_ctx=context_tokens,
            reasoning=False,
            keep_alive="10m",
        )
    raise ValueError(f"unknown model provider in {spec!r} (supported: ollama:<model>)")
