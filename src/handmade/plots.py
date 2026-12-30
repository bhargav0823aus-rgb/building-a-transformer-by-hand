"""Draw the loss curve and one attention map from the trained model."""
import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .model import GPT  # noqa: E402
from .tokenizer import BPETokenizer  # noqa: E402

BLUE, ORANGE, GREY = "#2563a8", "#c2571a", "#666666"


def main(artifacts="artifacts", results="results"):
    report = json.loads(Path(results, "language_model.json").read_text())
    h = report["history"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, colour, label in (("train", ORANGE, "training batch"), ("val", BLUE, "validation")):
        ax.plot([r["step"] for r in h], [r[key] for r in h], color=colour, lw=2, label=label)
    name, best = min(((k, v["nats_per_token"]) for k, v in report["test"].items() if "gram" in k), key=lambda r: r[1])
    ax.axhline(best, color=GREY, ls="--", lw=1.5, label=f"best n-gram baseline ({name}, test)")
    ax.set(xlabel="Training step", ylabel="Loss (nats per token)", title="Transformer loss during training")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(Path(results, "loss.png"), dpi=150)

    tok = BPETokenizer.load(Path(artifacts, "tokenizer.json"))
    saved = torch.load(Path(artifacts, "model.pt"), map_location="cpu")
    model = GPT(**saved["config"]).eval()
    model.load_state_dict(saved["state"])
    ids = tok.encode("for name in names:\n    print(name)")
    for block in model.blocks:
        block.attn.keep_weights = True
    with torch.no_grad():
        model(torch.tensor([ids]))
    labels = [repr(tok.decode([i]))[1:-1] for i in ids]
    n = len(model.blocks)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, layer in zip(axes, (0, n // 2, n - 1)):
        ax.imshow(model.blocks[layer].attn.last_weights[0].mean(0), cmap="Blues", vmin=0)
        ax.set_xticks(range(len(ids)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(ids)), labels, fontsize=8)
        ax.set_title(f"Layer {layer + 1}, average of heads")
    axes[0].set_ylabel("Token doing the looking")
    axes[1].set_xlabel("Token being looked at")
    fig.tight_layout()
    fig.savefig(Path(results, "attention.png"), dpi=150)


if __name__ == "__main__":
    main()
