"""Save the fine-tuned model, write its model card, and load it again."""

import json
from pathlib import Path

from transformers import pipeline


def save_model(model, tokenizer, folder: str | Path) -> Path:
    """Write the weights, the configuration and the tokenizer files to a folder."""
    folder = Path(folder)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


def load_classifier(folder_or_model_id: str | Path):
    """A text-classification pipeline from a local folder or a Hub model id."""
    return pipeline("text-classification", model=str(folder_or_model_id))


def label_scores(classifier, text: str) -> dict[str, float]:
    """The score for every label, in the form Gradio's Label component accepts."""
    results = classifier(text, top_k=None)
    return {item["label"]: float(item["score"]) for item in results}


def write_model_card(folder: str | Path, final: dict) -> Path:
    """Write README.md, the model card, using the scores in reports/final.json."""
    rows = []
    for method, test in final["test"].items():
        own = final["own_messages"][method]
        rows.append(
            f"| {method} | {test['accuracy']:.4f} | {test['macro_f1']:.4f} "
            f"| {own['accuracy']:.4f} |"
        )
    table = "\n".join(rows)
    settings = final["settings"][final["chosen"]]
    card = f"""---
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
---

# Lakeshore ticket sorter

DistilBERT fine-tuned ({final["chosen"]}) to suggest one of four queues for a
short support message to Lakeshore Bike Share: billing, bike_fault, station and
account.

## Intended use

A suggestion for the person who sorts support messages by hand. A person
should still check the queue before a message is answered.

## Training data

{final["n"]} invented messages, a stratified sample (seed {final["seed"]}) of the
training rows made by `tickets_data.py` (1,200 messages split 60/20/20).
Learning rate {settings["lr"]}, {settings["epochs"]} epochs, batch size 16.

## Results

Every method was trained on the same {final["n"]} examples and scored on the
same 240 test rows, once. The last column is 40 messages written by hand.

| method | test accuracy | test macro F1 | own 40 accuracy |
|---|---|---|---|
{table}

## Limitations

The training text was invented by a script and repeats a small set of sentence
patterns, so the scores are likely higher than on real customer messages. About
one message in eight says nothing about its topic, so no model can be right
every time. The model only knows these four queues and English text.
"""
    path = Path(folder) / "README.md"
    path.write_text(card)
    return path


if __name__ == "__main__":
    with open("reports/final.json") as f:
        final = json.load(f)
    print("wrote", write_model_card("model", final))
