"""
Build the prompt from retrieved passages and parse the model's answer into claims.

The prompt rules map to the brief's requirements:
  - answer ONLY from the numbered passages          -> grounding, verifiable output
  - cite [n] after every sentence                   -> traceable evidence
  - keep dose, population, time point and region    -> avoids false contradictions (E)
  - write NOT IN EVIDENCE when something is missing -> identifies missing information (F)
  - no personal medical advice                      -> responsible use
"""

import re

ROLE_STYLE = {
    "analyst": "Write for a health policy analyst: structured, comparative, note where sources differ.",
    "researcher": "Write for a clinical researcher: precise, keep trial names, doses, endpoints and time points.",
    "fact_checker": "Write for a fact-checker. If the question states a claim, begin with Supported, Not supported "
                    "or Mixed and then give the evidence; otherwise answer the question directly.",
    "public": "Write for a member of the public in plain language without jargon. Do not give personal "
              "medical advice; say that dosing and treatment decisions belong to a doctor.",
}

SYSTEM = """You answer questions about GLP-1 drugs (semaglutide, tirzepatide) using ONLY the numbered evidence passages.
Rules:
1. Every sentence must END with the number of the passage it comes from, like [2] or [1][3].
   Never start a sentence with a number in brackets and never write "passage [2]" inside a sentence.
   State the facts themselves; do not describe the passages.
2. Use only facts stated in the passages. Do not use outside knowledge.
3. Always keep the dose, patient group, time point and region (US or EU) of each number.
4. If passages report different values, say so and give both, each with its citation.
5. If the passages do not contain the answer, write exactly: NOT IN EVIDENCE.
6. Keep the answer short: at most 6 sentences."""


def label(hit):
    where = f"page {hit['page']}" if hit.get("page") else hit.get("section", "")
    return f"{hit['title']} ({where}, {hit.get('doc_date') or 'no date'})"


NO_ADVICE = ("\n7. The question asks for personal medical advice. Do NOT say whether the person should "
             "start, stop, switch or change a medicine or dose. State only general facts from the passages "
             "and say that this decision belongs to their doctor.")


def build_prompt(question, hits, role="analyst", personal=False):
    evidence = "\n\n".join(f"[{i}] {label(h)}\n{h['text']}" for i, h in enumerate(hits, 1))
    user = f"Evidence passages:\n\n{evidence}\n\nQuestion: {question}\n\n{ROLE_STYLE.get(role, '')}"
    return SYSTEM + (NO_ADVICE if personal else ""), user


SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[0-9])")
CITE_RE = re.compile(r"\[(\d+)\]")
LEAD_RE = re.compile(r"^((?:\[\d+\]\s*(?:(?:,|and)\s*)?)+)")         # "[1] and [4] text" at line start
# "text. [1]" -> "text [1]." only when the next word starts a new sentence (capital or line end);
# in "text. [8] indicates ..." the [8] is the subject of the NEXT sentence (seen in testing).
TRAIL_RE = re.compile(r"([.!?])[ \t]+((?:\[\d+\][ \t]*)+)(?=$|[A-Z])")
PASSAGE_REF_RE = re.compile(r"\b(passages?|sources?)\s*((?:\[\d+\][,\s]*(?:and\s*)?)+)", re.I)


def split_claims(answer, n_passages):
    """Split the answer into sentences ("claims") and read each one's citations.
    WHY sentences: each one is checked separately, so one wrong number does not hide
    behind five correct sentences.
    WHY the extra rules: models put citations in different places. Seen in testing:
    "text [1]." (asked for), "text. [1]" (after the full stop) and "[1] text." (at the
    start of a line). All three must give the citation to the right sentence."""
    claims = []
    for line in answer.strip().splitlines():
        line = line.strip()
        lead = LEAD_RE.match(line)
        line_cites = CITE_RE.findall(lead.group(1)) if lead else []
        line = line[lead.end():] if lead else line
        line = TRAIL_RE.sub(r" \2\1", line)
        line = PASSAGE_REF_RE.sub(r"\1 \2", line)     # "passages [1], [2]" -> "passages"
        for sent in SENT_RE.split(line):
            sent = sent.strip()
            found = CITE_RE.findall(sent) or line_cites
            cites = sorted({int(n) for n in found if 1 <= int(n) <= n_passages})
            text = CITE_RE.sub("", sent)
            text = re.sub(r"\s*,(\s*,)*\s*(and\s*)?(?=[\s.;:])", "", text)   # leftovers of "[1], [2] and [3]"
            text = re.sub(r"\s+", " ", re.sub(r"\s+([.,;:])", r"\1", text)).strip()
            text = re.sub(r"^(?:,|and)\s+", "", text)
            if text[:1].islower():                 # "[8] indicates ..." lost its subject
                text = "The source " + text
            # WHY skip: a bare verdict ("Not supported.") or a "Source: ..." line is not a
            # factual claim and cannot be checked against evidence (seen in testing).
            # WHY the last check: small models sometimes repeat a sentence; count it once
            if (text and len(text.split()) >= 4 and not re.match(r"(source|sources|evidence)\s*:", text, re.I)
                    and text.lower() not in {c["text"].lower() for c in claims}):
                claims.append({"text": text, "citations": cites})
    return claims


ADVICE_CLAIM_RE = re.compile(r"\byou (should|must|can|could|need to)\b|\b(switch|stop|start) (to|taking)\b", re.I)


def is_advice(claim_text):
    """WHY: even if the evidence supports some facts, a sentence telling the person what to
    do with their own treatment is never allowed as an answer."""
    return bool(ADVICE_CLAIM_RE.search(claim_text))


ADVICE_RE = re.compile(r"\b(should i|can i|i take|i am taking|i'm taking|my (dose|doctor|weight|prescription)|"
                       r"for me|safe for me|is it ok for me)\b", re.I)


def asks_personal_advice(question):
    """WHY a rule: a request for personal treatment advice must never be answered as
    advice, whichever role is selected. The system still shows general label facts."""
    return bool(ADVICE_RE.search(question))
