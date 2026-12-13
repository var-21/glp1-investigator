"""
STEP 3 OF EVERY QUESTION: CHECK THE ANSWER (requirement F: self-verification)

The language model wrote an answer. Before we show it, every sentence ("claim") is checked
against the passages. We never ask the language model "are you sure?": it would grade its
own work. Instead we use two independent checks:

  1. An NLI model (natural language inference). It reads a passage and a claim and says:
       entailment    -> the passage says the claim
       contradiction -> the passage says the opposite
       neutral       -> the passage does not say it
  2. A number check: every number in the claim must also be in the passage.
     WHY: NLI models are weak with numbers ("22.5%" vs "31.7%" can still look fine),
     and a wrong number is the most dangerous mistake in a medical answer.

Each claim gets one verdict: "supported", "contradicted" or "unsupported".
"""

import re

from src import config


# ---------------------------------------------------------------------------
# 1. NUMBERS
# ---------------------------------------------------------------------------

# A number is "1,961", "22.5" or "15". Two rules make sure we only take real values:
#   (?<![A-Za-z0-9/])  -> not glued to letters on the left, so the digits inside a drug
#                          code like "LY3298176" or "NCT04184622" are ignored
#   (?![A-Za-z0-9])    -> not glued to letters on the right
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9])")


def clean_number(text_number):
    """Write a number in one standard way so equal values compare equal:
    "1,961" -> "1961", "16.0" -> "16", "22.50" -> "22.5"."""
    value = float(text_number.replace(",", ""))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def numbers(text):
    """All numbers in a text, cleaned. The minus sign is ignored on purpose:
    "lost 22.5%" and "a change of -22.5%" state the same value."""
    return {clean_number(n) for n in NUMBER_PATTERN.findall(text)}


# ---------------------------------------------------------------------------
# 1b. NAMES AND REGIONS (the same idea as the number check)
# ---------------------------------------------------------------------------
# WHY (dev run 2): the NLI model confirmed "Mounjaro is approved for weight management in both
# the EU and the US" from an EU passage alone (Q43), and "labels for semaglutide (Wegovy, Ozempic,
# Rybelsus, Zepbound)" although Zepbound is tirzepatide (Q37). NLI looks at the overall meaning
# and overlooks one wrong name or one extra region. So, like numbers, names and regions in a
# claim must be in the passages that support it.

BRANDS = ["ozempic", "wegovy", "rybelsus", "mounjaro", "zepbound"]
REGION_PATTERNS = {"US": r"\b(US|U\.S\.|USA|United States|FDA)\b", "EU": r"\b(EU|Europe|European|EMA)\b"}


def brand_names(text):
    low = text.lower()
    return {b for b in BRANDS if b in low}


def regions_named(text):
    return {region for region, pattern in REGION_PATTERNS.items() if re.search(pattern, text)}


def passage_regions(hit):
    """A label belongs to its region; any passage also counts for a region it names."""
    found = regions_named(hit["text"])
    if hit.get("region") in ("US", "EU"):
        found.add(hit["region"])
    return found


# ---------------------------------------------------------------------------
# 2. THE NLI MODEL
# ---------------------------------------------------------------------------

class NLIModel:
    """A small transformer (DeBERTa) trained for NLI by its makers. We use it as-is."""

    def __init__(self, model_name=config.NLI_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        # WHY read the labels from the model: the order (entailment first or second?)
        # differs between NLI models, and guessing it wrong would flip every verdict.
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]

    def probs_many(self, premises, hypothesis):
        """Score ONE claim against SEVERAL passages in one go (a batch is faster).
        Returns one {"entailment": .., "neutral": .., "contradiction": ..} per passage."""
        inputs = self.tokenizer(premises, [hypothesis] * len(premises), return_tensors="pt",
                                padding=True, truncation="only_first", max_length=512)
        with self.torch.no_grad():
            probabilities = self.model(**inputs).logits.softmax(-1).tolist()
        return [dict(zip(self.labels, p)) for p in probabilities]

    def probs(self, premise, hypothesis):
        """Score one claim against one passage."""
        return self.probs_many([premise], hypothesis)[0]


# ---------------------------------------------------------------------------
# 3. HELPERS
# ---------------------------------------------------------------------------

def split_into_windows(passage, size=2):
    """The passage itself, plus short pieces of it ("windows") of 2 sentences each.

    WHY: the NLI model was trained on short sentences. In a long, list-like passage
    ("Sponsor: ... Phase: ... Enrollment: ...") it often answers "neutral" even when the
    passage clearly says the claim (seen in testing: 0.00). Checking short pieces as
    well, and keeping the best score, fixes that (the idea of SummaC, Laban et al. 2022).

    The first sentence (it names the trial or the label) is put in front of every window,
    so a claim like "SURMOUNT-5 found ..." can still see which trial the piece is about."""
    sentences = [s for s in re.split(r"(?<=[.!?;])\s+", passage) if s.strip()]
    if len(sentences) <= size:
        return [passage]
    first = sentences[0]
    windows = [passage]
    for start in range(1, len(sentences) - size + 2):
        window = " ".join(sentences[start:start + size])
        windows.append(window if window.startswith(first) else first + " " + window)
    return windows


def passage_text(hit):
    """What the checker reads for one passage: its heading (document title and date) + its text.
    WHY the heading: the prompt shows the model "Title (date)" above each passage, so the model
    may use the year or the document name. Without the heading the checker could not confirm
    them (dev question Q49: "2026" was marked as a number not in the source)."""
    date = hit.get("doc_date") or ""
    return f"{hit['title']} ({date}). {hit['text']}" if date else f"{hit['title']}. {hit['text']}"


def word_overlap(claim, passage):
    """Share of the claim's words that also appear in the passage (0 to 1)."""
    claim_words = set(re.findall(r"[a-z0-9]+", claim.lower()))
    passage_words = set(re.findall(r"[a-z0-9]+", passage.lower()))
    return len(claim_words & passage_words) / max(1, len(claim_words))


def most_similar_passages(claim, hits, how_many, leave_out=()):
    """Numbers (1, 2, ...) of the passages that share the most words with the claim."""
    candidates = [n for n in range(1, len(hits) + 1) if n not in leave_out]
    candidates.sort(key=lambda n: -word_overlap(claim, passage_text(hits[n - 1])))
    return candidates[:how_many]


def best_entailment(nli, claim, premises):
    """premises: a list of (passage_number, text).
    Returns the highest entailment score, which passage gave it, and all the scores."""
    if not premises:
        return 0.0, None, []
    scores = nli.probs_many([text for _, text in premises], claim)
    best = max(range(len(scores)), key=lambda i: scores[i].get("entailment", 0))
    return scores[best].get("entailment", 0), premises[best][0], scores


# ---------------------------------------------------------------------------
# 4. CHECK ONE CLAIM, IN 4 STAGES
# ---------------------------------------------------------------------------
# WHY stages: checking every piece of every passage took up to 130 s per answer (seen in
# testing). Most claims are settled in stage 1 or 2, which are quick, so we stop early.

def check_claim(nli, claim, hits, fallback_passages=2):
    text = claim["text"]
    threshold = config.SUPPORT_THRESHOLD
    correction_note = ""

    # Which passages to check? The ones the claim cites. A claim without a citation is
    # still checked (never trusted): against the 3 passages most similar to it.
    cited = claim["citations"] or most_similar_passages(text, hits, how_many=3)

    # Stage 1: the whole cited passages
    whole = [(n, passage_text(hits[n - 1])) for n in cited]
    score, source, scores = best_entailment(nli, text, whole)
    # WHY only stage 1 decides "contradicted": a short piece about another drug
    # "contradicts" almost anything (seen in testing).
    contradiction = max((s.get("contradiction", 0) for s in scores), default=0)

    # Stage 2: short pieces (windows) of the cited passages
    if score < threshold:
        windows = [(n, w) for n in cited for w in split_into_windows(passage_text(hits[n - 1]))[1:]]
        window_score, window_source, window_scores = best_entailment(nli, text, windows)
        if window_score > score:
            score, source = window_score, window_source

        # Stage 3: the best piece of EACH cited passage, joined together.
        # WHY: "Ozempic and Rybelsus carry a boxed warning" needs two passages at once.
        if score < threshold and len(cited) > 1 and window_scores:
            best_piece = {}
            for (n, piece), s in zip(windows, window_scores):
                if s.get("entailment", 0) >= best_piece.get(n, (0, ""))[0]:
                    best_piece[n] = (s.get("entailment", 0), piece)
            joined = " ".join(piece for _, piece in best_piece.values())
            joined_score, _, _ = best_entailment(nli, text, [(cited[0], joined)])
            if joined_score > score:
                score, source = joined_score, list(cited)

    # Stage 4: right fact, wrong citation? Try the uncited passages most similar to the claim.
    if score < threshold and claim["citations"]:
        others = most_similar_passages(text, hits, fallback_passages, leave_out=cited)
        pieces = [(n, w) for n in others for w in split_into_windows(passage_text(hits[n - 1]))]
        other_score, other_source, _ = best_entailment(nli, text, pieces)
        if other_score >= threshold:
            score, source = other_score, other_source
            correction_note = f" (cited {claim['citations']}, corrected)"

    # Which passage(s) back the claim, and the number check against them
    if isinstance(source, list):
        support = source
    elif source:
        support = [source]
    else:
        support = cited
    support_text = " ".join(passage_text(hits[n - 1]) for n in support)
    missing = sorted(numbers(text) - numbers(support_text))
    missing_names = sorted(brand_names(text) - brand_names(support_text))
    support_regions = set().union(*(passage_regions(hits[n - 1]) for n in support)) if support else set()
    missing_regions = sorted(regions_named(text) - support_regions)
    label = ", ".join(f"[{n}]" for n in support)

    # The verdict
    if missing:
        verdict, why = "unsupported", f"number(s) {', '.join(missing)} not found in the cited passage"
    elif missing_names:
        verdict, why = "unsupported", f"name(s) {', '.join(missing_names)} not found in the supporting passage"
    elif missing_regions:
        verdict, why = "unsupported", f"says something about {', '.join(missing_regions)}, but no {'/'.join(missing_regions)} passage supports it"
    elif score >= threshold:
        verdict, why = "supported", f"passage {label} entails it ({score:.2f}){correction_note}"
    elif contradiction >= config.CONTRADICT_THRESHOLD:
        verdict, why = "contradicted", f"a cited passage contradicts it ({contradiction:.2f})"
    else:
        verdict, why = "unsupported", f"no passage entails it (best {score:.2f})"

    return {**claim, "verdict": verdict, "why": why, "citation_ok": not correction_note,
            "entailment": round(score, 3), "support_passage": support[0] if support else None}


class Verifier:
    """Keeps the NLI model and checks all claims of one answer."""

    def __init__(self, nli, fallback_passages=2):
        self.nli = nli
        self.fallback_passages = fallback_passages

    def check_claim(self, claim, hits):
        return check_claim(self.nli, claim, hits, self.fallback_passages)

    def check(self, claims, hits):
        return [self.check_claim(c, hits) for c in claims]
