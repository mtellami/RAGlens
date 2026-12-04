"""FastAPI entrypoint for the Vercel demo."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

from fastapi import FastAPI

from src.generation import (
    DEFAULT_MODEL, NO_EVIDENCE, GeneratedAnswer, answer_messages,
)

from .demo_assets import model_weights, unpack_workspace
from .server import create_app

_ROOT = Path(__file__).resolve().parent.parent
_LOG = logging.getLogger(__name__)


class DemoGenerator:
    """Run the bundled quantized Qwen model on the function's CPU."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.model: Any = None

    def generate(self, question: str, excerpts: list[str]) -> GeneratedAnswer:
        """Run a single answer with bounded input and output token counts."""
        selected = [
            excerpt.encode()[:1000].decode(errors="ignore")
            for excerpt in excerpts[:3]
        ]
        messages = answer_messages(
            question.encode()[:1000].decode(errors="ignore"),
            [f"[{i}] {text}" for i, text in enumerate(selected, start=1)],
            cite=True,
        )
        prompt = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Qwen is busy. Try again shortly.")
        try:
            if self.model is None:
                from llama_cpp import Llama

                self.model = Llama(
                    model_path=str(model_weights()), n_ctx=6144,
                    n_threads=2, n_threads_batch=2, verbose=False,
                )
            tokens = self.model.tokenize(prompt.encode(), special=True)
            result = self.model.create_completion(
                prompt=tokens, max_tokens=128, temperature=0,
                stop=["<|im_end|>", "<|endoftext|>"],
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            _LOG.error("Qwen could not complete: %s", error)
            raise RuntimeError("Qwen generation is unavailable.") from None
        finally:
            self.lock.release()
        return GeneratedAnswer(
            result["choices"][0]["text"].strip() or NO_EVIDENCE,
            list(range(len(selected))), result["usage"]["prompt_tokens"],
        )


def create_demo() -> FastAPI:
    """Load the compressed snapshot into the function's temporary workspace."""
    directory = TemporaryDirectory(prefix="raglens-demo-")
    workspace = Path(directory.name)
    unpack_workspace(_ROOT / "demo_workspace", workspace)
    app = create_app(workspace, DEFAULT_MODEL, demo_generator=DemoGenerator())
    app.state.workspace_directory = directory
    return app
