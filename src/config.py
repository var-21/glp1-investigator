"""
Settings in one place. Change a value here instead of searching the code.
The models here are pretrained and used as-is; the only model we fine-tune is the DistilBERT
intent classifier (src/nlu/intent.py). Licences are on the model pages.
"""

# Answer writer (requirement G: model size and backend are resource experiments).
# "ollama"       -> quantised model in the Ollama app: fast on a CPU, recommended
# "transformers" -> full-precision model loaded in Python: slower, no extra install
LLM_BACKEND = "ollama"
OLLAMA_MODEL = "qwen2.5:3b"                     # also try "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434"

# 1.5B gives better answers; 0.5B is ~3x faster and needs ~2 GB RAM instead of ~4 GB.
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"        # transformers backend; 1.5B: "Qwen/Qwen2.5-1.5B-Instruct"
LLM_MAX_NEW_TOKENS = 250

# Claim checker: natural language inference (premise -> hypothesis: entail / neutral / contradict)
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

# Retrieval
TOP_K = 5                  # passages given to the LLM

# Verification thresholds. WHY these start values: 0.5 = "more likely than not".
# They are tuned later on the DEV questions only, never on the test set.
SUPPORT_THRESHOLD = 0.5    # entailment probability needed to call a claim supported
CONTRADICT_THRESHOLD = 0.5
MIN_SUPPORTED_SHARE = 0.5  # below this share of supported claims: re-retrieve, then abstain
