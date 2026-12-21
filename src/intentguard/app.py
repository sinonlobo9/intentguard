"""Gradio demo with confidence bars and human hand-off.

python -m intentguard.app outputs/lora_v2/model
"""

from __future__ import annotations

import sys

from .predict import IntentClassifier

EXAMPLES = [
    "I lost my card, please freeze it",
    "My card still hasn't arrived after two weeks",
    "Why was I charged a fee for topping up?",
    "Can I get a virtual card for online shopping?",
    "The exchange rate on my last payment looks wrong",
]


def build_demo(clf: IntentClassifier):
    import gradio as gr

    def classify(text: str, threshold: float):
        if not text.strip():
            return "Please enter a query.", {}
        clf.handoff_threshold = threshold
        p = clf.predict([text], k=5)[0]
        verdict = f"Route to a human agent (confidence {p.confidence:.0%})" if p.needs_human else f"**{p.label}**"
        return verdict, dict(p.top_k)

    with gr.Blocks(title="IntentGuard") as demo:
        gr.Markdown(
            "## IntentGuard: banking intent classifier\nDistilBERT + LoRA. Low-confidence queries are handed to a human."
        )
        text = gr.Textbox(label="Customer message", lines=2)
        threshold = gr.Slider(0.0, 0.95, value=clf.handoff_threshold, step=0.05, label="Hand-off threshold")
        btn = gr.Button("Classify", variant="primary")
        verdict = gr.Markdown()
        bars = gr.Label(num_top_classes=5, label="Top intents")
        gr.Examples(EXAMPLES, inputs=text)
        btn.click(classify, [text, threshold], [verdict, bars])
        text.submit(classify, [text, threshold], [verdict, bars])
    return demo


if __name__ == "__main__":
    build_demo(IntentClassifier.from_dir(sys.argv[1] if len(sys.argv) > 1 else "outputs/lora_v2/model")).launch()
