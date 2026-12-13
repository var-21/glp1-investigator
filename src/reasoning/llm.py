"""
THE LANGUAGE MODEL THAT WRITES THE ANSWER (Qwen2.5 Instruct, pretrained, used as-is)

WHY a local model: the brief prefers it, it costs nothing per question, and no text leaves
the laptop. WHY Qwen2.5: small instruction-following models that can "answer only from
these passages and cite them", Apache 2.0 licence, run on a CPU.

Two ways to run it, chosen in src/config.py (LLM_BACKEND):
  "ollama"        the Ollama app runs a 4-bit compressed model: fast, so 3B fits a laptop
  "transformers"  the full model loaded in Python: no extra install, but slow on a CPU

Both have the same method:  generate(system_message, user_message) -> answer text
"""

from src import config


class LocalLLM:
    """Qwen loaded with the transformers library (like the class notebooks)."""

    def __init__(self, model_name=config.LLM_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # WHY float32: half precision is often slower on laptop CPUs
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()

    def generate(self, system, user, max_new_tokens=config.LLM_MAX_NEW_TOKENS):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # WHY the chat template: instruct models were trained on exactly this turn format
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                         do_sample=False,             # WHY: same answer every run
                                         repetition_penalty=1.05)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]          # drop the prompt part
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OllamaLLM:
    """Qwen running in the Ollama app (https://ollama.com). We send the prompt over HTTP.

    WHY: Ollama stores each weight in ~4 bits instead of 32 ("quantised"), so the model
    needs ~8x less memory and runs several times faster on a CPU. That makes a 3B model
    (far more reliable than 0.5B) usable on a laptop.

    One-time setup: install Ollama, then in a terminal:  ollama pull qwen2.5:3b
    """

    def __init__(self, model_name=config.OLLAMA_MODEL, url=config.OLLAMA_URL):
        import requests
        self.requests = requests
        self.model = model_name
        self.name = f"ollama:{model_name}"
        self.url = url
        try:
            requests.get(url, timeout=3)
        except requests.RequestException:
            raise RuntimeError(f"Ollama is not running at {url}. Start the Ollama app, "
                               f"then run: ollama pull {model_name}")

    def generate(self, system, user, max_new_tokens=config.LLM_MAX_NEW_TOKENS):
        request = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            # WHY temperature 0: the same question always gets the same answer (repeatable results)
            "options": {"temperature": 0, "num_predict": max_new_tokens, "num_ctx": 4096},
        }
        reply = self.requests.post(f"{self.url}/api/chat", json=request, timeout=600)
        reply.raise_for_status()
        return reply.json()["message"]["content"].strip()


def get_llm():
    """The model chosen in src/config.py."""
    if config.LLM_BACKEND == "ollama":
        return OllamaLLM()
    return LocalLLM()
