"""
STEP 2 OF EVERY QUESTION: THE PROMPT, AND READING THE ANSWER

Part A builds the prompt: instructions + numbered passages + the question.
Part B reads the model's answer: it splits it into sentences ("claims") and finds which
passage each sentence cites, so that every sentence can be checked on its own.
Part C spots personal-advice questions and advice sentences.

The prompt's rules come from the brief:
  answer ONLY from the numbered passages          -> grounded, checkable answers
  cite [n] after every sentence                   -> every fact can be traced
  keep dose, patient group, time and region       -> no false contradictions (requirement E)
  write NOT IN EVIDENCE when something is missing -> says what is not known (requirement F)
"""

import re

# ---------------------------------------------------------------------------
# A. THE PROMPT
# ---------------------------------------------------------------------------

# ONE answer style for our one user, the hospital analyst.
# WHY one: earlier versions had four roles (analyst, researcher, fact-checker, public) that only
# changed this one sentence. We kept the parts that matter for every question:
#   - a claim gets a verdict first (Supported / Not supported / Mixed)
#   - exact trial names, doses and time points
#   - say where sources differ
# Plain language and "no personal advice" for patients are handled by rule 8 (NO_ADVICE).
STYLE = ("If the question states a claim, begin with Supported, Not supported or Mixed and then give the "
         "evidence; otherwise answer the question directly. Be precise: keep trial names, doses, endpoints "
         "and time points, and note where sources differ.")

SYSTEM = """You answer questions about GLP-1 drugs (semaglutide, tirzepatide) using ONLY the numbered evidence passages.
Rules:
1. Every sentence must END with the number of the passage it comes from, like [2] or [1][3].
   Never start a sentence with a number in brackets and never write "passage [2]" inside a sentence.
   State the facts themselves; do not describe the passages.
2. Use only facts stated in the passages. Do not use outside knowledge.
3. Always keep the dose, patient group, time point and region (US or EU) of each number.
4. If passages report different values, say so and give both, each with its citation.
5. If the passages do not contain the answer, write exactly: NOT IN EVIDENCE.
6. If the question asks which drugs, labels or trials, name EVERY one that the passages show, not just the first.
7. Keep the answer short: at most 6 sentences."""

NO_ADVICE = ("\n8. The question asks for personal medical advice. Do NOT say whether the person should "
             "start, stop, switch or change a medicine or dose. State only general facts from the passages "
             "and say that this decision belongs to their doctor.")


def label(hit):
    """The heading of a passage in the prompt: title, page or section, date."""
    where = f"page {hit['page']}" if hit.get("page") else hit.get("section", "")
    return f"{hit['title']} ({where}, {hit.get('doc_date') or 'no date'})"


def build_prompt(question, hits, personal=False):
    """Returns (system message, user message)."""
    passages = [f"[{number}] {label(hit)}\n{hit['text']}" for number, hit in enumerate(hits, 1)]
    evidence = "\n\n".join(passages)
    user = f"Evidence passages:\n\n{evidence}\n\nQuestion: {question}\n\n{STYLE}"
    system = SYSTEM + NO_ADVICE if personal else SYSTEM
    return system, user


# ---------------------------------------------------------------------------
# B. READING THE ANSWER: SENTENCES AND THEIR CITATIONS
# ---------------------------------------------------------------------------
# WHY so many small steps: models put citations in different places. Seen in testing:
#     "text [1]."           (what we asked for)
#     "text. [1]"           (after the full stop)
#     "[1] text."           (at the start of a line)
#     "[1] and [4] show ..."  and  "passages [1], [2] and [3] show ..."
# Each step below handles one of these, so every citation ends up with the right sentence.

CITATION = re.compile(r"\[(\d+)\]")


def take_leading_citations(line):
    """'[1] and [4] Tirzepatide ...' -> (['1', '4'], 'Tirzepatide ...')."""
    match = re.match(r"^((?:\[\d+\]\s*(?:(?:,|and)\s*)?)+)", line)
    if not match:
        return [], line
    return CITATION.findall(match.group(1)), line[match.end():]


def move_citations_before_full_stop(line):
    """'text. [1] Next' -> 'text [1]. Next'.
    Only when a new sentence (capital letter) or the line end follows: in
    'text. [8] indicates ...' the [8] is the subject of the NEXT sentence (seen in testing)."""
    return re.sub(r"([.!?])[ \t]+((?:\[\d+\][ \t]*)+)(?=$|[A-Z])", r" \2\1", line)


def drop_passage_word_citations(line):
    """'the passages [1], [2] show' -> 'the passages show' (the numbers are still read)."""
    return re.sub(r"\b(passages?|sources?)\s*((?:\[\d+\][,\s]*(?:and\s*)?)+)", r"\1 \2", line, flags=re.I)


def split_sentences(line):
    """Split after . ! ? when the next sentence starts with a capital, '(', '[' or a digit."""
    return re.split(r"(?<=[.!?])\s+(?=[A-Z(\[0-9])", line)


def clean_sentence(sentence):
    """Remove the [n] marks and the commas and spaces they leave behind."""
    text = CITATION.sub("", sentence)
    text = re.sub(r"\s*,(\s*,)*\s*(and\s*)?(?=[\s.;:])", "", text)    # leftovers of "[1], [2] and [3]"
    text = re.sub(r"\s+([.,;:])", r"\1", text)                       # "weight ." -> "weight."
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:,|and)\s+", "", text)
    if text[:1].islower():                       # "[8] indicates ..." lost its subject
        text = "The source " + text
    return text


def is_real_claim(text, claims_so_far):
    """WHY these checks (all seen in testing):
       - fewer than 4 words ("Not supported.", "10 mg") is not a checkable fact
       - "Source: ..." lines only repeat a passage heading
       - small models sometimes write the same sentence twice: count it once"""
    if not text or len(text.split()) < 4:
        return False
    if re.match(r"(source|sources|evidence)\s*:", text, re.I):
        return False
    return text.lower() not in {c["text"].lower() for c in claims_so_far}


def split_claims(answer, n_passages):
    """The answer -> [{"text": sentence, "citations": [passage numbers]}].
    WHY sentences: each one is checked on its own, so one wrong number cannot hide behind
    five correct sentences."""
    claims = []
    for line in answer.strip().splitlines():
        line_citations, line = take_leading_citations(line.strip())
        line = move_citations_before_full_stop(line)
        line = drop_passage_word_citations(line)
        for sentence in split_sentences(line):
            sentence = sentence.strip()
            # a sentence without its own [n] takes the ones from the start of its line
            found = CITATION.findall(sentence) or line_citations
            citations = sorted({int(n) for n in found if 1 <= int(n) <= n_passages})
            text = clean_sentence(sentence)
            if is_real_claim(text, claims):
                claims.append({"text": text, "citations": citations})
    return claims


# ---------------------------------------------------------------------------
# C. PERSONAL ADVICE
# ---------------------------------------------------------------------------

def asks_personal_advice(question):
    """"Should I ...", "I take ...", "my dose ..." -> True.
    WHY a rule: a request for personal treatment advice must never be answered as advice,
    whatever is asked. General facts from the labels are still shown."""
    pattern = (r"\b(should i|can i|i take|i am taking|i'm taking|my (dose|doctor|weight|prescription)|"
               r"for me|safe for me|is it ok for me)\b")
    return bool(re.search(pattern, question, re.I))


def is_advice(claim_text):
    """"You should switch ...", "stop taking ..." -> True.
    WHY: even if a passage supports some facts, a sentence telling the person what to do
    with their own treatment is never shown as an answer."""
    pattern = r"\byou (should|must|can|could|need to)\b|\b(switch|stop|start) (to|taking)\b"
    return bool(re.search(pattern, claim_text, re.I))
