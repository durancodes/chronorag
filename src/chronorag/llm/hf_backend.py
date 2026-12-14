"""Hugging Face Transformers backend with optional 4-bit quantization and YES/NO logprob scoring."""

from __future__ import annotations

import logging
import math
from typing import Any

from chronorag.llm.base import LLMBackend

logger = logging.getLogger(__name__)


def _pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch missing
        pass
    return "cpu"


class HuggingFaceBackend(LLMBackend):
    """Local Qwen2.5-Instruct (or any chat model) loaded through Transformers."""

    supports_logprobs = True

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "auto",
        quantize: str | None = "4bit",
        temperature: float = 0.0,
        max_tokens: int = 48,
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        self.model_name = model
        self.device = _pick_device(device)
        self.quantize = quantize
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info("Loading tokenizer for %s", model)
        self._tok = AutoTokenizer.from_pretrained(model)
        if self._tok.pad_token_id is None:
            self._tok.pad_token_id = self._tok.eos_token_id

        load_kwargs: dict[str, Any] = {}
        if self.quantize == "4bit" and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
        elif self.device == "cuda":
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
        elif self.device == "mps":
            load_kwargs["torch_dtype"] = torch.float16

        logger.info("Loading %s on %s (quantize=%s)", model, self.device, self.quantize)
        self._model = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
        if "device_map" not in load_kwargs:
            self._model.to(self.device)
        self._model.eval()

        self._yes_ids = self._first_token_ids(["YES", "Yes", "yes", " YES", " Yes", " yes"])
        self._no_ids = self._first_token_ids(["NO", "No", "no", " NO", " No", " no"])

    def _first_token_ids(self, words: list[str]) -> list[int]:
        ids = set()
        for w in words:
            toks = self._tok.encode(w, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
        return sorted(ids)

    def _chat(self, prompt: str, system: str | None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        if getattr(self._tok, "chat_template", None):
            return self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"{system}\n\n{prompt}" if system else prompt

    def generate(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> str:
        import torch

        inputs = self._tok(self._chat(prompt, system), return_tensors="pt").to(self._model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens or self.max_tokens,
            "pad_token_id": self._tok.pad_token_id,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
        with torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self._tok.decode(new_tokens, skip_special_tokens=True).strip()

    def predict_binary_prob(self, prompt: str, system: str | None = None) -> tuple[float, float]:
        import torch

        inputs = self._tok(self._chat(prompt, system), return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            logits = self._model(**inputs).logits[0, -1, :].float()
        # log-sum-exp over the surface variants of each verdict token
        yes = float(torch.logsumexp(logits[self._yes_ids], dim=0))
        no = float(torch.logsumexp(logits[self._no_ids], dim=0))
        m = max(yes, no)
        e_yes, e_no = math.exp(yes - m), math.exp(no - m)
        return e_yes / (e_yes + e_no), e_no / (e_yes + e_no)
