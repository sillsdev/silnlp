from typing import Any


class LiteLLMLoader:
    def load(self) -> Any:
        # Deferred import, because the import is slow and the package is optional.
        try:
            import litellm
        except ImportError as e:
            raise ImportError(
                "Remote LLM experiments require the 'litellm' package, which is part of the "
                "'llm' extra. Install it with `uv sync --extra llm`."
            ) from e
        # Its feedback banner, printed on every failure, buries the warnings that say what failed.
        litellm.suppress_debug_info = True
        return litellm
