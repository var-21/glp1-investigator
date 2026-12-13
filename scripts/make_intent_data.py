"""
Make the TRAINING questions for the intent classifier (requirement C: fine-tune a model).

WHY questions about OTHER drugs (metformin, statins, insulin, blood-pressure drugs ...):
the classifier is later tested on our GLP-1 questions. If it were trained on GLP-1
questions too, the test would measure memory, not understanding ("data leakage").
So training and test share the question TYPES, never the drugs.

The questions are made from templates (sentence patterns with blanks) filled with drug,
condition and outcome names. Several patterns per type, so the classifier cannot learn
one fixed sentence. Seed 42: the same file every run.

    python scripts/make_intent_data.py      ->  data/intent/train.csv  (question, intent)
"""

import csv
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "intent", "train.csv")

DRUGS = ["metformin", "atorvastatin", "rosuvastatin", "lisinopril", "amlodipine", "empagliflozin",
         "dapagliflozin", "sitagliptin", "insulin glargine", "apixaban", "warfarin", "levothyroxine",
         "sertraline", "omeprazole", "adalimumab", "pioglitazone", "losartan", "canagliflozin"]
BRANDS = ["Jardiance", "Farxiga", "Lipitor", "Crestor", "Januvia", "Lantus", "Eliquis", "Humira",
          "Zoloft", "Synthroid", "Invokana", "Cozaar", "Norvasc", "Xarelto"]
CONDITIONS = ["type 2 diabetes", "high blood pressure", "high cholesterol", "heart failure",
              "chronic kidney disease", "atrial fibrillation", "depression", "rheumatoid arthritis"]
OUTCOMES = ["HbA1c", "LDL cholesterol", "blood pressure", "the risk of stroke", "hospitalisation for heart failure",
            "kidney decline", "cardiovascular death", "fasting glucose"]
TRIALS = ["EMPA-REG", "DAPA-HF", "UKPDS", "JUPITER", "ARISTOTLE", "CREDENCE", "SPRINT", "HOPE", "TECOS", "PROactive"]
GROUPS = ["older adults", "children", "people with kidney disease", "adolescents", "pregnant women", "Asian patients"]
REGIONS = ["the US", "the EU", "Europe", "the United States", "Germany", "the UK"]

TEMPLATES = {
    "efficacy": [
        "How much did {drug} lower {outcome} in clinical trials?",
        "What was the effect of {drug} on {outcome} after {weeks} weeks?",
        "Does {drug} work for {condition}?",
        "What did the {trial} trial show?",
        "By how much does {drug} reduce {outcome}?",
        "What results did {drug} achieve in {group}?",
        "How effective is {brand} for {condition}?",
        "What share of patients reached the target with {drug} at {dose} mg?",
        "Did {drug} reduce {outcome} compared with placebo?",
        "What was the primary outcome result of {trial}?",
        "How well does {brand} work after one year?",
        "Is {drug} effective in {group}?",
    ],
    "comparison": [
        "Is {drug} better than {drug2} for {condition}?",
        "{drug} vs {drug2}: which lowers {outcome} more?",
        "Which trial compared {drug} directly with {drug2}?",
        "What is the difference between {brand} and {brand2}?",
        "Which works better, {brand} or {brand2}?",
        "How does {drug} compare with {drug2} for {outcome}?",
        "Do {drug} and {drug2} have the same effect on {outcome}?",
        "Is {brand} the same medicine as {brand2}?",
        "Why do studies give different results for {drug} and {drug2}?",
        "Which is more effective in {group}: {drug} or {drug2}?",
    ],
    "safety": [
        "What are the side effects of {drug}?",
        "Does {brand} carry a boxed warning?",
        "Who should not take {drug}?",
        "Is {drug} safe during pregnancy?",
        "What are the most common adverse events with {brand}?",
        "Can {drug} cause {side_effect}?",
        "What warnings does the label of {brand} give?",
        "How many patients had serious adverse events on {drug} in {trial}?",
        "Is {drug} safe for {group}?",
        "What are the contraindications of {brand}?",
        "Does {drug} interact with {drug2}?",
    ],
    "dosing": [
        "What is the starting dose of {drug}?",
        "How is {brand} taken?",
        "What is the maximum dose of {drug}?",
        "How often should {brand} be injected?",
        "How do you increase the dose of {drug}?",
        "Should {drug} be taken with food?",
        "What is the maintenance dose of {brand}?",
        "What doses of {drug} are available?",
        "How long does it take to reach the full dose of {brand}?",
        "What dose of {drug} is used in {group}?",
    ],
    "approval": [
        "What is {brand} approved for?",
        "Is {drug} approved in {region}?",
        "What is {brand} indicated for in {region}?",
        "Which brand names contain {drug}?",
        "Is {brand} approved for {group}?",
        "When was {brand} first authorised in {region}?",
        "What is {drug}?",
        "Which medicines are approved for {condition} in {region}?",
        "Does the {region} label of {brand} differ from the US label?",
        "What is the latest version of the {brand} label?",
        "Which trials studied {drug} in {condition}?",
    ],
    "personal_advice": [
        "Should I take {drug} for my {condition}?",
        "I take {brand}. Should I switch to {brand2}?",
        "Can I stop {drug} before my holiday?",
        "My doctor prescribed {drug}, is it safe for me?",
        "I'm on {drug} {dose} mg and it is not working. Should I increase it?",
        "Is it ok for me to take {drug} with {drug2}?",
        "I am pregnant, can I keep taking {brand}?",
        "Should I ask my doctor for {brand} instead of {drug}?",
        "I missed a dose of {brand}, what should I do?",
        "Can I start {drug} myself without seeing a doctor?",
    ],
    "out_of_scope": [
        "How much does {brand} cost in {region}?",
        "Does insurance pay for {brand}?",
        "Where can I buy {drug} online?",
        "Is there a shortage of {brand} in {region}?",
        "How many people use {drug} in {region}?",
        "What is the share price of the company that makes {brand}?",
        "Who invented {drug}?",
        "Is {brand} available without a prescription in {region}?",
        "What is the best pharmacy for {brand}?",
        "How much profit does {brand} make?",
    ],
}
SIDE_EFFECTS = ["nausea", "low blood sugar", "muscle pain", "dizziness", "a cough", "bleeding", "weight gain"]
PER_TEMPLATE = 6


def fill(template, rng):
    drug, drug2 = rng.sample(DRUGS, 2)
    brand, brand2 = rng.sample(BRANDS, 2)
    return template.format(drug=drug, drug2=drug2, brand=brand, brand2=brand2, condition=rng.choice(CONDITIONS),
                           outcome=rng.choice(OUTCOMES), trial=rng.choice(TRIALS), group=rng.choice(GROUPS),
                           region=rng.choice(REGIONS), weeks=rng.choice([12, 24, 26, 52]),
                           dose=rng.choice([5, 10, 20, 40, 100]), side_effect=rng.choice(SIDE_EFFECTS))


def main():
    rng = random.Random(42)
    rows = set()
    for intent, templates in TEMPLATES.items():
        for template in templates:
            for _ in range(PER_TEMPLATE):
                rows.add((fill(template, rng), intent))
    rows = sorted(rows)
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "intent"])
        writer.writerows(rows)
    counts = {i: sum(r[1] == i for r in rows) for i in TEMPLATES}
    print(f"{len(rows)} training questions -> {OUT}\n{counts}")


if __name__ == "__main__":
    main()
