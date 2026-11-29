"""The app that runs on the Space. It loads the model from the Hub."""

import gradio as gr
from transformers import pipeline

MODEL = "heli2062/lakeshore-ticket-sorter"
classifier = pipeline("text-classification", model=MODEL)


def classify(text: str) -> dict[str, float]:
    """A score for every queue, or a clear message when the box is empty."""
    if not text.strip():
        raise gr.Error("Please type a support message first.")
    results = classifier(text, top_k=None)
    return {item["label"]: float(item["score"]) for item in results}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Support message"),
    outputs=gr.Label(num_top_classes=4, label="Suggested queue"),
    title="Lakeshore ticket sorter",
    examples=[
        ["I was charged twice for one ride."],
        ["The dock would not let me return the bike."],
    ],
)

if __name__ == "__main__":
    demo.launch()
