"""Local Gradio demo: enter a claim and an evidence passage, get a label + probabilities.
Checks the claim only against the supplied evidence (no web lookup).

Usage:
    python app.py --ckpt outputs/l6_contrastive
"""
import argparse
import json

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/l6_contrastive")
ap.add_argument("--share", action="store_true", help="also create a public gradio.live link")
args = ap.parse_args()

info = json.load(open(f"{args.ckpt}/info.json"))
head_index = info["head_index"]
max_len = info["args"]["max_len"]
tok = AutoTokenizer.from_pretrained(f"{args.ckpt}/best")
model = AutoModelForSequenceClassification.from_pretrained(f"{args.ckpt}/best").eval()


@torch.no_grad()
def check(claim, evidence):
    enc = tok(evidence, claim, truncation="only_first", max_length=max_len, return_tensors="pt")
    probs = torch.softmax(model(**enc).logits[0], -1)[head_index]
    return {l: float(p) for l, p in zip(LABELS, probs)}


gr.Interface(
    fn=check,
    inputs=[gr.Textbox(label="Claim", lines=2), gr.Textbox(label="Evidence", lines=4)],
    outputs=gr.Label(label="Prediction", num_top_classes=3),
    title="FactCheck-Lite",
    description="Does the evidence support, refute, or not address the claim?",
    examples=[
        ["The research center opened in Chicago in 2018.", "The research center opened in Chicago in 2018."],
        ["The research center opened in Chicago in 2018.", "The research center opened in Chicago in 2016."],
        ["The research center opened in Chicago in 2018.", "The research center has around 300 staff."],
    ],
).launch(share=args.share)
