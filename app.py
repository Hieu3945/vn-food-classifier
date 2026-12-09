"""Gradio web demo: upload or take a photo of a Vietnamese dish, see the top 3 guesses.

Run it (needs a trained checkpoint, see README):
    python app.py
then open http://127.0.0.1:7860 in your browser.

The checkpoint path comes from MODEL_PATH, or runs/efficientnet_b0-finetune/best.pt.
Put a few of your own photos in an `examples/` folder and they appear under the demo as
one-click examples.

The same file runs on Hugging Face Spaces (see scripts/deploy_space.py).
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
from PIL import Image

from src.predict import FoodClassifier, checkpoint_path, display_name

EXAMPLES_DIR = Path("examples")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LOW_CONFIDENCE = 0.5  # below this, tell the user the model is not sure

INTRO = (
    "# 🍜 Vietnamese Food Classifier\n"
    "Upload a photo of a Vietnamese dish (phở, bánh mì, cơm tấm, bún bò Huế...) and the model "
    "shows its 3 best guesses. It knows 30 dishes and was trained on the "
    "[30VNFoods](https://www.kaggle.com/quandang/vietnamese-foods) dataset by fine-tuning "
    "an EfficientNet-B0."
)
NO_MODEL_MESSAGE = (
    "**No trained model found** at `{path}`. Train one (see the README), put `best.pt` "
    "there or set `MODEL_PATH`, then restart the app."
)


# --- Plain functions: no Gradio inside, so they are easy to test -----------------------


def classify(
    image: Image.Image | None, classifier: FoodClassifier | None
) -> tuple[dict[str, float], str]:
    """Return (scores for gr.Label, a short message) for one photo."""
    if classifier is None:
        return {}, NO_MODEL_MESSAGE.format(path=checkpoint_path())
    if image is None:
        return {}, "Upload a photo first."

    probs = classifier.probabilities(image)
    scores = {display_name(label): prob for label, prob in probs.items()}
    best_label, best_prob = next(iter(scores.items()))
    if best_prob < LOW_CONFIDENCE:
        message = (
            f"Not sure (best guess **{best_label}**, {best_prob:.0%}). The photo may show "
            "several dishes, or a dish the model does not know."
        )
    else:
        message = f"Looks like **{best_label}** ({best_prob:.0%} sure)."
    return scores, message


def example_images(folder: Path = EXAMPLES_DIR) -> list[str]:
    """Paths of the example photos in ``folder`` (sorted), or [] if there are none."""
    if not folder.is_dir():
        return []
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def load_default_classifier() -> FoodClassifier | None:
    """Load the model from MODEL_PATH / the default run, or None if it is not there yet."""
    path = checkpoint_path()
    return FoodClassifier.from_checkpoint(path) if path.is_file() else None


# --- Gradio layout ---------------------------------------------------------------------


def build_demo(
    classifier: FoodClassifier | None = None, examples: list[str] | None = None
) -> gr.Blocks:
    """Build (but do not launch) the Gradio app."""

    def on_classify(image: Image.Image | None) -> tuple[dict[str, float], str]:
        return classify(image, classifier)

    with gr.Blocks(title="Vietnamese Food Classifier") as demo:
        gr.Markdown(INTRO)
        if classifier is None:
            gr.Markdown(NO_MODEL_MESSAGE.format(path=checkpoint_path()))
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Photo of a dish", sources=["upload", "webcam"])
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="Top 3 guesses")
                message = gr.Markdown()
        if examples:
            gr.Examples(examples=examples, inputs=image)

        button.click(on_classify, inputs=image, outputs=[label, message])
        # Also run as soon as a photo is uploaded, taken or picked from the examples.
        image.change(on_classify, inputs=image, outputs=[label, message])
    return demo


if __name__ == "__main__":
    build_demo(load_default_classifier(), example_images()).launch()
