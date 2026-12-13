"""
Local language model that writes answers (pretrained Qwen2.5 Instruct, used as-is).

WHY a local model: the brief prefers it, it costs nothing per question, and no document
text leaves the laptop. WHY Qwen2.5: small instruct models that follow "answer only from
these passages and cite them" reasonably well, Apache 2.0 licence, run on a CPU.

The LLM never answers from its own memory on purpose: the prompt gives it numbered
evidence passages and the verifier afterwards rejects claims the passages do not support.
"""

from src import config


class LocalLLM:
    def __init__(self, model_name=config.LLM_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # WHY float32 on CPU: half precision is often slower on laptop CPUs
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        self.model.eval()
        self.torch = torch

    def generate(self, system, user, max_new_tokens=config.LLM_MAX_NEW_TOKENS):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # WHY the chat template: instruct models were trained on this exact turn format
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False,          # WHY greedy: same answer every run
                                      repetition_penalty=1.05)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OllamaLLM:
    """Same interface, but the model runs in the Ollama app (https://ollama.com).

    WHY: Ollama runs 4-bit quantised models through llama.cpp. Each weight is stored in
    ~4 bits instead of 32, so the model needs ~8x less memory and runs several times
    faster on a laptop CPU. That makes a 3B model (much more reliable than 0.5B) usable.
    The trade-off, quantisation error, is small for models of this size; we measure
    quality and speed of both backends in the resource experiments (requirement G).

    Setup once: install Ollama, then in a terminal:  ollama pull qwen2.5:3b
    """

    def __init__(self, model_name=config.OLLAMA_MODEL, url=config.OLLAMA_URL):
        import requests
        self.name, self.url, self.requests = f"ollama:{model_name}", url, requests
        self.model = model_name
        try:
            requests.get(url, timeout=3)
        except requests.RequestException:
            raise RuntimeError(f"Ollama is not running at {url}. Start the Ollama app, "
                               f"then run: ollama pull {model_name}")

    def generate(self, system, user, max_new_tokens=config.LLM_MAX_NEW_TOKENS):
        r = self.requests.post(f"{self.url}/api/chat", timeout=600, json={
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            # WHY temperature 0: same answer for the same question, so results are repeatable
            "options": {"temperature": 0, "num_predict": max_new_tokens, "num_ctx": 4096},
        })
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


def get_llm():
    """The backend chosen in src/config.py (LLM_BACKEND)."""
    return OllamaLLM() if config.LLM_BACKEND == "ollama" else LocalLLM()
