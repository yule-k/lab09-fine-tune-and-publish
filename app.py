"""A small Gradio app for the ticket sorter. Run it with: python app.py"""

import sys

import gradio as gr

from share import label_scores, load_classifier


def classify(classifier, text: str) -> dict[str, float]:
    """A score for every queue, or a clear message when the box is empty."""
    if not text.strip():
        raise gr.Error("Please type a support message first.")
    return label_scores(classifier, text)


def build_app(classifier) -> gr.Interface:
    return gr.Interface(
        fn=lambda text: classify(classifier, text),
        inputs=gr.Textbox(lines=3, label="Support message"),
        outputs=gr.Label(num_top_classes=4, label="Suggested queue"),
        title="Lakeshore ticket sorter",
        examples=[
            ["I was charged twice for one ride."],
            ["The dock would not let me return the bike."],
        ],
    )


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "model"
    build_app(load_classifier(model)).launch()
