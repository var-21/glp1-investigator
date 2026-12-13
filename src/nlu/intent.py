"""
QUESTION-TYPE ("INTENT") CLASSIFIER - requirement C: fine-tune a transformer and compare it
with a simpler baseline.

What it does: reads a question and predicts one of 7 types:
    efficacy         how well does it work, trial results
    comparison       A versus B, which is better, are they the same
    safety           side effects, warnings, who must not use it, pregnancy
    dosing           doses and how to take it
    approval         what it is approved for, where, for whom, brands, which trials, versions
    personal_advice  "should I ...", "can I ...", "my dose ..."
    out_of_scope     price, insurance, sales, availability

What it is for: the router. Today personal-advice questions are found with a hand-written
rule ("should i", "can i", "i take" ...). The rule misses questions worded differently
("I missed a dose, what now?"). A trained classifier can recognise the TYPE of question
from examples instead of fixed words.

Training data: questions about OTHER drugs (data/intent/train.csv, scripts/make_intent_data.py).
Test data: our GLP-1 questions (eval/intent_labels.csv). WHY: no GLP-1 question is ever
trained on, so the test shows whether the model learned the question TYPE (no leakage).

Two models:
    baseline     TF-IDF word weights + logistic regression (classic, trains in a second)
    fine-tuned   DistilBERT (a small BERT, 66M parameters) with a classification layer on
                 top, all weights trained further on our examples for a few epochs
"""

import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_FILE = os.path.join(ROOT, "data", "intent", "train.csv")
TEST_FILE = os.path.join(ROOT, "eval", "intent_labels.csv")
MODEL_DIR = os.path.join(ROOT, "models", "intent_distilbert")

INTENTS = ["efficacy", "comparison", "safety", "dosing", "approval", "personal_advice", "out_of_scope"]


def load(path):
    """-> (questions, labels)"""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return [r["question"] for r in rows], [r["intent"] for r in rows]


# ---------------------------------------------------------------------------
# 1. BASELINE: TF-IDF + LOGISTIC REGRESSION (as in the class notebooks)
# ---------------------------------------------------------------------------

def train_baseline(questions, labels):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    # WHY word pairs (ngram 1-2): "should i" and "how much" carry the type better than single words
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
                          LogisticRegression(max_iter=2000))
    model.fit(questions, labels)
    return model


# ---------------------------------------------------------------------------
# 2. FINE-TUNED DISTILBERT
# ---------------------------------------------------------------------------

def fine_tune(questions, labels, epochs=4, learning_rate=5e-5, batch_size=16, seed=42,
              base_model="distilbert-base-uncased", save_to=MODEL_DIR):
    """A plain PyTorch training loop (like the BERT notebook in class).
    WHY these settings: 4 epochs and lr 5e-5 are the usual starting point for fine-tuning
    BERT-like models on a few hundred examples; more epochs over-fit the templates."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(INTENTS),
        id2label=dict(enumerate(INTENTS)), label2id={l: i for i, l in enumerate(INTENTS)})
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    targets = torch.tensor([INTENTS.index(l) for l in labels])

    model.train()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(questions))          # new random order every epoch
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            inputs = tokenizer([questions[i] for i in batch], padding=True, truncation=True,
                               max_length=64, return_tensors="pt")
            output = model(**inputs, labels=targets[batch])   # the model computes the loss itself
            output.loss.backward()                            # gradients
            optimizer.step()                                  # update all weights a little
            optimizer.zero_grad()
            total_loss += output.loss.item() * len(batch)
        print(f"epoch {epoch}: average loss {total_loss / len(questions):.3f}")

    model.eval()
    if save_to:
        os.makedirs(save_to, exist_ok=True)
        model.save_pretrained(save_to)
        tokenizer.save_pretrained(save_to)
    return IntentClassifier(model, tokenizer)


class IntentClassifier:
    """The fine-tuned model, ready to predict."""

    def __init__(self, model, tokenizer):
        import torch
        self.torch, self.model, self.tokenizer = torch, model, tokenizer

    @classmethod
    def load(cls, folder=MODEL_DIR):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        return cls(AutoModelForSequenceClassification.from_pretrained(folder).eval(),
                   AutoTokenizer.from_pretrained(folder))

    def predict_proba(self, questions):
        inputs = self.tokenizer(questions, padding=True, truncation=True, max_length=64, return_tensors="pt")
        with self.torch.no_grad():
            return self.model(**inputs).logits.softmax(-1).numpy()

    def predict(self, questions):
        return [INTENTS[i] for i in self.predict_proba(questions).argmax(axis=1)]


# ---------------------------------------------------------------------------
# 3. SCORES
# ---------------------------------------------------------------------------

def scores(true_labels, predicted):
    """Accuracy, macro F1 (every type counts the same, also the rare ones),
    F1 per type, and the confusion matrix (rows = true type, columns = predicted)."""
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    present = [l for l in INTENTS if l in set(true_labels) | set(predicted)]
    return {
        "accuracy": round(accuracy_score(true_labels, predicted), 3),
        "macro_f1": round(f1_score(true_labels, predicted, labels=present, average="macro", zero_division=0), 3),
        "per_type": pd.DataFrame(classification_report(true_labels, predicted, labels=present,
                                                       zero_division=0, output_dict=True)).T.round(2),
        "confusion": pd.DataFrame(confusion_matrix(true_labels, predicted, labels=present),
                                  index=present, columns=present),
    }
