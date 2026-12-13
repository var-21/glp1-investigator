"""
The whole question-answering flow in one class.

    system = InvestigationSystem.load()
    result = system.ask("How much weight did people lose with tirzepatide 15 mg in SURMOUNT-1?",
                        role="analyst")

Flow:
  1. retrieve evidence (router picks strategy and filters)
  2. personal-advice check -> general information only, never advice
  3. LLM writes an answer citing passage numbers
  4. verifier checks every claim (NLI + numbers)
  5. too few supported claims -> re-retrieve once using the unsupported claims as queries,
     answer again, check again (requirement F: "re-retrieve")
  6. still too few -> abstain: say what IS supported and that the rest is not in the documents
  7. package: supported facts, unsupported / contradicted claims, sources, timings

Every step's duration is recorded, because latency is one of the resource measurements (G).
"""

import time

from src import config
from src.reasoning.answer import asks_personal_advice, build_prompt, is_advice, split_claims


class InvestigationSystem:
    def __init__(self, retriever, llm, verifier):
        self.retriever, self.llm, self.verifier = retriever, llm, verifier

    @classmethod
    def load(cls):
        from src.reasoning.llm import get_llm
        from src.retrieval.retriever import Retriever
        from src.verify.verifier import NLIModel, Verifier
        return cls(Retriever.load(), get_llm(), Verifier(NLIModel()))

    def _answer_once(self, question, hits, role, timings, personal=False):
        system, user = build_prompt(question, hits, role, personal)
        t = time.time()
        raw = self.llm.generate(system, user)
        timings["generate_s"] = timings.get("generate_s", 0) + round(time.time() - t, 2)
        # WHY "starts with": the 3B model sometimes writes NOT IN EVIDENCE and then adds
        # general knowledge anyway; the admission wins, the rest is not used.
        if raw.strip().upper().startswith("NOT IN EVIDENCE"):
            return raw, []
        t = time.time()
        claims = self.verifier.check(split_claims(raw, len(hits)), hits)
        timings["verify_s"] = timings.get("verify_s", 0) + round(time.time() - t, 2)
        if personal:
            for c in claims:
                if is_advice(c["text"]):
                    c["verdict"], c["why"] = "unsupported", "personal treatment advice is never given"
        return raw, claims

    def ask(self, question, role="analyst", strategy="auto", k=config.TOP_K):
        timings, notes = {}, []
        t = time.time()
        hits, plan = self.retriever.search(question, k=k, strategy=strategy)
        timings["retrieve_s"] = round(time.time() - t, 2)

        personal = asks_personal_advice(question)
        if personal:
            notes.append("This looks like a question about personal treatment. The system shows general "
                         "information from official documents only; decisions about your treatment "
                         "belong to your doctor or pharmacist.")
            role = "public"

        if not hits:
            return self._package(question, role, plan, [], "", [], timings, notes, abstained=True)

        raw, claims = self._answer_once(question, hits, role, timings, personal)
        share = self._supported_share(claims)

        # Re-retrieval: search again for what could not be verified, then answer again.
        if claims and share < config.MIN_SUPPORTED_SHARE:
            weak = " ".join(c["text"] for c in claims if c["verdict"] != "supported")
            extra, _ = self.retriever.search(weak, k=k, strategy=strategy)
            seen = {h["chunk_id"] for h in hits}
            merged = (hits + [h for h in extra if h["chunk_id"] not in seen])[:k + 3]
            raw2, claims2 = self._answer_once(question, merged, role, timings, personal)
            if self._supported_share(claims2) > share:
                hits, raw, claims, share = merged, raw2, claims2, self._supported_share(claims2)
                notes.append("Some claims could not be verified at first; the system searched again "
                             "and answered from the extended evidence.")

        abstained = (not claims) or share < config.MIN_SUPPORTED_SHARE
        return self._package(question, role, plan, hits, raw, claims, timings, notes, abstained)

    @staticmethod
    def _supported_share(claims):
        return sum(c["verdict"] == "supported" for c in claims) / len(claims) if claims else 0.0

    @staticmethod
    def _package(question, role, plan, hits, raw, claims, timings, notes, abstained):
        timings["total_s"] = round(sum(v for k, v in timings.items() if k.endswith("_s")), 2)
        return {
            "question": question, "role": role, "plan": plan,
            "answer_raw": raw,
            "supported": [c for c in claims if c["verdict"] == "supported"],
            "contradicted": [c for c in claims if c["verdict"] == "contradicted"],
            "unsupported": [c for c in claims if c["verdict"] == "unsupported"],
            "abstained": abstained,
            "abstain_message": ("The documents do not contain enough verified evidence to answer this "
                                "question fully. Only the statements marked supported below are backed "
                                "by the sources.") if abstained else "",
            "notes": notes,
            "sources": [{"n": i, "doc_id": h["doc_id"], "title": h["title"], "page": h.get("page"),
                         "section": h.get("section"), "date": h.get("doc_date"), "region": h.get("region"),
                         "text": h["text"], "ranks": h.get("ranks")} for i, h in enumerate(hits, 1)],
            "timings": timings,
        }
