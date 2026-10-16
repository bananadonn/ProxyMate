"""The one place ProxyMate talks to an LLM.

Both providers go through the official openai SDK: Ollama serves an OpenAI-compatible
API under /v1, and Azure OpenAI uses the SDK's AzureOpenAI client. Replies come back
in the same shape either way (choices[0].message.content), so nothing downstream
needs to know which provider answered. Pick one with LLM_PROVIDER=ollama|azure.
"""
from functools import lru_cache

from openai import AsyncAzureOpenAI, AsyncOpenAI

from app import config

AZURE_SETTINGS = (
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_DEPLOYMENT",
    "AZURE_OPENAI_API_VERSION",
)


class LLMConfigError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def client() -> AsyncOpenAI:
    if config.LLM_PROVIDER == "azure":
        missing = [name for name in AZURE_SETTINGS if not getattr(config, name)]
        if missing:
            raise LLMConfigError(f"LLM_PROVIDER=azure but these are not set in .env: {', '.join(missing)}")
        return AsyncAzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
            timeout=config.LLM_TIMEOUT,
        )
    if config.LLM_PROVIDER == "ollama":
        # Ollama ignores the key, but the SDK requires one
        return AsyncOpenAI(
            base_url=f"{config.OLLAMA_URL}/v1",
            api_key="ollama",
            timeout=config.LLM_TIMEOUT,
        )
    raise LLMConfigError(f"Unknown LLM_PROVIDER {config.LLM_PROVIDER!r}; use 'ollama' or 'azure'")


def model_name() -> str:
    if config.LLM_PROVIDER == "azure":
        return config.AZURE_OPENAI_DEPLOYMENT
    return config.OLLAMA_MODEL


async def chat_completion(body: dict) -> dict:
    """Send an OpenAI-style chat request and return the OpenAI-style response as a dict.

    The caller's `model` and `stream` are ignored: the proxy decides which model answers,
    and it needs the whole reply at once so it can log it.
    """
    extra = {k: v for k, v in body.items() if k not in ("model", "messages", "stream")}
    response = await client().chat.completions.create(
        model=model_name(),
        messages=body["messages"],
        stream=False,
        extra_body=extra or None,
    )
    return response.model_dump(exclude_none=True)
