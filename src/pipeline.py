"""
THE WHOLE QUESTION -> ANSWER FLOW IN ONE PLACE

    system = InvestigationSystem.load()
    result = system.ask("How much weight did people lose with tirzepatide 15 mg in SURMOUNT-1?")

What ask() does:
  1. find passages                      (src/retrieval/retriever.py)
  2. personal question? -> plain language, general facts only, note to see a doctor
  3. the language model writes an answer citing passage numbers  (src/reasoning/)
  4. every sentence is checked          (src/verify/verifier.py)
  5. fewer than half confirmed? -> search again with the unconfirmed sentences, answer again
     (requirement F: "re-retrieve")
  6. still fewer than half? -> abstain: show only what is confirmed
  7. return everything: confirmed / contradicted / unconfirmed sentences, sources, timings
  8. evidence analysis (requirement E): facts, conflicts and why they differ, inferences, gaps

Every step is timed, because speed is one of the resource measurements (requirement G).
"""

import os
import re
import time

from src import config
from src.reasoning.answer import asks_personal_advice, build_prompt, is_advice, split_claims
from src.reasoning.evidence_analysis import analyse_evidence

ADVICE_NOTE = ("This looks like a question about personal treatment. The system shows general "
               "information from official documents only; decisions about your treatment "
               "belong to your doctor or pharmacist.")
RETRY_NOTE = ("Some claims could not be verified at first; the system searched again "
              "and answered from the extended evidence.")
ABSTAIN_MESSAGE = ("The documents do not contain enough verified evidence to answer this "
                   "question fully. Only the statements marked supported below are backed "
                   "by the sources.")


def supported_share(claims):
    """Share of sentences that were confirmed (0 to 1)."""
    if not claims:
        return 0.0
    return sum(c["verdict"] == "supported" for c in claims) / len(claims)


def add_time(timings, step, start):
    timings[step] = timings.get(step, 0) + round(time.time() - start, 2)


class InvestigationSystem:
    def __init__(self, retriever, llm, verifier, intent_model=None):
        self.retriever = retriever
        self.llm = llm
        self.verifier = verifier
        self.intent_model = intent_model      # fine-tuned DistilBERT question-type classifier, or None

    def is_personal(self, question):
        """Personal-advice question if the hand-written rule OR the fine-tuned classifier says so.
        WHY both: the rule caught 1 of 5 differently worded personal questions in notebook 05,
        the classifier 4 of 5, and neither called a non-personal GLP-1 question personal."""
        if asks_personal_advice(question):
            return True
        if self.intent_model is not None:
            return self.intent_model.predict([question])[0] == "personal_advice"
        return False

    @classmethod
    def load(cls):
        """Load the real models and the index (takes some seconds)."""
        from src.reasoning.llm import get_llm
        from src.retrieval.retriever import Retriever
        from src.verify.verifier import NLIModel, Verifier
        from src.nlu.intent import MODEL_DIR, IntentClassifier
        # the classifier is optional: it exists once notebook 05 has been run
        intent_model = IntentClassifier.load() if os.path.exists(MODEL_DIR) else None
        return cls(Retriever.load(), get_llm(), Verifier(NLIModel()), intent_model)

    def write_and_check(self, question, hits, timings, personal=False):
        """Steps 3 and 4: the model writes an answer, then every sentence is checked."""
        system, user = build_prompt(question, hits, personal)
        start = time.time()
        raw_answer = self.llm.generate(system, user)
        add_time(timings, "generate_s", start)

        # The model sometimes writes NOT IN EVIDENCE and then adds general knowledge anyway:
        # then the admission wins. But it also wrote NOT IN EVIDENCE followed by the right answer
        # WITH citations (dev Q49). So: refuse only if nothing after it cites a passage; otherwise
        # drop the phrase and let the checker judge the rest, as for any answer.
        if raw_answer.strip().upper().startswith("NOT IN EVIDENCE"):
            rest = raw_answer.strip()[len("NOT IN EVIDENCE"):].lstrip(" .:\n")
            if not re.search(r"\[\d+\]", rest):
                return raw_answer, []
            raw_answer = rest

        start = time.time()
        claims = self.verifier.check(split_claims(raw_answer, len(hits)), hits)
        add_time(timings, "verify_s", start)

        if personal:                       # advice is never allowed, even if a passage "supports" it
            for c in claims:
                if is_advice(c["text"]):
                    c["verdict"], c["why"] = "unsupported", "personal treatment advice is never given"
        return raw_answer, claims

    def ask(self, question, strategy="auto", k=config.TOP_K):
        timings, notes = {}, []

        # Step 1: find passages
        start = time.time()
        # multi-step: a question about both drugs or both regions is searched in parts (requirement D)
        hits, plan = self.retriever.search_multi_step(question, k=k, strategy=strategy)
        timings["retrieve_s"] = round(time.time() - start, 2)

        # Step 2: personal question?
        personal = self.is_personal(question)
        if personal:
            notes.append(ADVICE_NOTE)
        if not hits:
            result = self.package(question, plan, [], "", [], timings, notes, abstained=True)
            result["analysis"] = analyse_evidence(question, result)
            return result

        # Steps 3 and 4: write and check
        raw_answer, claims = self.write_and_check(question, hits, timings, personal)
        share = supported_share(claims)

        # Step 5: too little confirmed -> search again with the unconfirmed sentences
        if claims and share < config.MIN_SUPPORTED_SHARE:
            unconfirmed = " ".join(c["text"] for c in claims if c["verdict"] != "supported")
            extra_hits, _ = self.retriever.search(unconfirmed, k=k, strategy=strategy)
            already = {h["chunk_id"] for h in hits}
            more_hits = (hits + [h for h in extra_hits if h["chunk_id"] not in already])[:k + 3]
            raw_answer2, claims2 = self.write_and_check(question, more_hits, timings, personal)
            if supported_share(claims2) > share:            # keep the second try only if it is better
                hits, raw_answer, claims = more_hits, raw_answer2, claims2
                share = supported_share(claims2)
                notes.append(RETRY_NOTE)

        # Step 6: abstain if still too little is confirmed
        abstained = (not claims) or share < config.MIN_SUPPORTED_SHARE
        result = self.package(question, plan, hits, raw_answer, claims, timings, notes, abstained)
        # Step 8 (requirement E): facts, conflicts (with the kind of difference), inferences, gaps
        result["analysis"] = analyse_evidence(question, result)
        return result

    @staticmethod
    def package(question, plan, hits, raw_answer, claims, timings, notes, abstained):
        """Step 7: everything the app and the evaluation need, in one dictionary."""
        timings["total_s"] = round(sum(v for name, v in timings.items() if name.endswith("_s")), 2)
        sources = []
        for number, h in enumerate(hits, 1):
            sources.append({"n": number, "doc_id": h["doc_id"], "title": h["title"], "page": h.get("page"),
                            "section": h.get("section"), "date": h.get("doc_date"), "region": h.get("region"),
                            "text": h["text"], "ranks": h.get("ranks")})
        return {
            "question": question, "plan": plan,
            "answer_raw": raw_answer,
            "supported": [c for c in claims if c["verdict"] == "supported"],
            "contradicted": [c for c in claims if c["verdict"] == "contradicted"],
            "unsupported": [c for c in claims if c["verdict"] == "unsupported"],
            "abstained": abstained,
            "abstain_message": ABSTAIN_MESSAGE if abstained else "",
            "notes": notes,
            "sources": sources,
            "timings": timings,
        }
