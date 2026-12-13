"""
Check every claim of an answer against its evidence (requirement F: self-verification).

Asking the LLM "are you sure?" is not verification: it grades its own work. Instead two
independent checks:

1. NLI model (pretrained cross-encoder, used as-is): given premise = cited passage and
   hypothesis = claim, it outputs probabilities for entailment / neutral / contradiction.
     entailment     -> the passage supports the claim
     contradiction  -> the passage says the opposite
     neutral        -> the passage does not say it
2. Number check (rule): every number in the claim must appear in a cited passage.
   WHY: NLI models are weak at numbers; "22.5%" vs "20.9%" can still look "entailed".
   A changed number is the most dangerous error in a medical answer.

Verdict per claim: supported / contradicted / unsupported.
"""

import re

from src import config

# WHY the look-behind: digits inside codes ("LY3298176", "NCT04184622", "EMA/123") are
# identifiers, not values; only free-standing numbers are checked (bug found in testing).
NUM_RE = re.compile(r"(?<![A-Za-z0-9/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9])")


def numbers(text):
    """All free-standing numbers in a text, normalised so equal values compare equal:
    "1,961" -> "1961", "16.0" -> "16", "-22.5" -> "22.5" (sign ignored: "lost 22.5%"
    and "change of -22.5%" state the same value)."""
    out = set()
    for n in NUM_RE.findall(text):
        v = float(n.replace(",", ""))
        out.add(f"{v:.4f}".rstrip("0").rstrip("."))
    return out


class NLIModel:
    def __init__(self, model_name=config.NLI_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.torch = torch
        # WHY read labels from the config: label order differs between NLI models
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]

    def probs_many(self, premises, hypothesis):
        """Score one claim against several premises in one batch (faster than one by one)."""
        enc = self.tok(premises, [hypothesis] * len(premises), return_tensors="pt", padding=True,
                       truncation="only_first", max_length=512)
        with self.torch.no_grad():
            ps = self.model(**enc).logits.softmax(-1).tolist()
        return [dict(zip(self.labels, p)) for p in ps]

    def probs(self, premise, hypothesis):
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation="only_first", max_length=512)
        with self.torch.no_grad():
            p = self.model(**enc).logits.softmax(-1)[0].tolist()
        return dict(zip(self.labels, p))


PREMISE_SENT_RE = re.compile(r"(?<=[.!?;])\s+")


def premise_windows(text, size=2):
    """The passage itself plus overlapping 2-sentence windows of it.
    WHY: an NLI model trained on short premises often says "neutral" when the supporting
    sentence is hidden in a long, list-like passage (seen in testing: 0.00 for a claim
    the passage clearly states). Checking short windows as well, and keeping the best
    score, is a standard fix (the idea behind SummaC, Laban et al. 2022).
    The passage's first sentence (trial name or label name) is kept in front of every
    window, so "SURMOUNT-5 ..." claims still see which trial the window is about."""
    sents = [s for s in PREMISE_SENT_RE.split(text) if s.strip()]
    if len(sents) <= size:
        return [text]
    head = sents[0]
    wins = [" ".join(sents[i:i + size]) for i in range(1, len(sents) - size + 2)]
    return [text] + [w if w.startswith(head) else f"{head} {w}" for w in wins]


WORD_RE = re.compile(r"[a-z0-9]+")


def overlap(a, b):
    wa = set(WORD_RE.findall(a.lower()))
    return len(wa & set(WORD_RE.findall(b.lower()))) / max(1, len(wa))


class Verifier:
    """Checks each claim in stages and stops at the first stage that supports it.
    WHY stages: checking every window of every passage took up to 130 s per answer
    (seen in testing). Most claims are settled by stage 1 or 2, which are cheap."""

    def __init__(self, nli, fallback_passages=2):
        self.nli = nli
        self.fallback_passages = fallback_passages

    def _best(self, premises, claim_text):
        """premises: list of (passage_no, text). One batched NLI call."""
        if not premises:
            return 0.0, None, []
        probs = self.nli.probs_many([t for _, t in premises], claim_text)
        i = max(range(len(probs)), key=lambda j: probs[j].get("entailment", 0))
        return probs[i].get("entailment", 0), premises[i][0], probs

    def check_claim(self, claim, hits):
        text, n = claim["text"], len(hits)
        # Uncited claims are still checked, not trusted: against the 3 passages that share
        # the most words with them (WHY not all: windows of all passages took ~60 s).
        cited = claim["citations"] or sorted(range(1, n + 1), key=lambda i: -overlap(text, hits[i - 1]["text"]))[:3]
        thr = config.SUPPORT_THRESHOLD
        note = ""

        # 1. whole cited passages
        ent, src, probs = self._best([(i, hits[i - 1]["text"]) for i in cited], text)
        contradiction = max((p.get("contradiction", 0) for p in probs), default=0)
        # 2. short windows of the cited passages
        if ent < thr:
            wins = [(i, w) for i in cited for w in premise_windows(hits[i - 1]["text"])[1:]]
            e2, s2, p2 = self._best(wins, text)
            if e2 > ent:
                ent, src = e2, s2
            # 3. best window of each cited passage joined together. WHY: "Ozempic AND
            # Rybelsus carry a boxed warning" needs two passages at once; no single one entails it.
            if ent < thr and len(cited) > 1 and p2:
                best_win = {}
                for (i, w), p in zip(wins, p2):
                    if p.get("entailment", 0) >= best_win.get(i, (0, ""))[0]:
                        best_win[i] = (p.get("entailment", 0), w)
                e3, _, _ = self._best([(cited[0], " ".join(w for _, w in best_win.values()))], text)
                if e3 > ent:
                    ent, src = e3, cited
        # 4. right fact, wrong citation: try the few uncited passages most similar to the claim
        if ent < thr and claim["citations"]:
            rest = sorted((i for i in range(1, n + 1) if i not in cited),
                          key=lambda i: -overlap(text, hits[i - 1]["text"]))[:self.fallback_passages]
            prem = [(i, w) for i in rest for w in premise_windows(hits[i - 1]["text"])]
            e4, s4, _ = self._best(prem, text)
            if e4 >= thr:
                ent, src, note = e4, s4, f" (cited {claim['citations']}, corrected)"

        src_list = src if isinstance(src, list) else ([src] if src else cited)
        missing_numbers = sorted(numbers(text) - numbers(" ".join(hits[i - 1]["text"] for i in src_list)))
        label = ", ".join(f"[{i}]" for i in src_list)

        if missing_numbers:
            verdict, why = "unsupported", f"number(s) {', '.join(missing_numbers)} not found in the cited passage"
        elif ent >= thr:
            verdict, why = "supported", f"passage {label} entails it ({ent:.2f}){note}"
        # WHY only whole cited passages count for "contradicted": a short window about a
        # different drug "contradicts" almost anything (seen in testing).
        elif contradiction >= config.CONTRADICT_THRESHOLD:
            verdict, why = "contradicted", f"a cited passage contradicts it ({contradiction:.2f})"
        else:
            verdict, why = "unsupported", f"no passage entails it (best {ent:.2f})"
        return {**claim, "verdict": verdict, "why": why, "citation_ok": not note,
                "entailment": round(ent, 3), "support_passage": src_list[0] if src_list else None}

    def check(self, claims, hits):
        return [self.check_claim(c, hits) for c in claims]
