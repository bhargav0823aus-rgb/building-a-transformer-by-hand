"""Train the GPT on the standard library, compare it with n-gram models, and save results."""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch

from .data import load_corpus
from .model import GPT, cross_entropy
from .ngram import NGram
from .sample import generate
from .tokenizer import BPETokenizer


def get_batch(ids, size, context, device):
    start = torch.randint(len(ids) - context - 1, (size,))
    rows = torch.stack([ids[s:s + context + 1] for s in start]).to(device)
    return rows[:, :-1], rows[:, 1:]


@torch.no_grad()
def evaluate(model, ids, context, device, amp, limit=None):
    """Loss over consecutive windows, so every token is scored at most once."""
    model.eval()
    n = (len(ids) - 1) // context
    n = min(n, limit) if limit else n
    total = 0.0
    for i in range(0, n, 32):
        rows = torch.stack([ids[j * context:(j + 1) * context + 1] for j in range(i, min(i + 32, n))]).to(device)
        with torch.autocast(device, torch.bfloat16, enabled=amp):
            logits = model(rows[:, :-1])
        total += cross_entropy(logits, rows[:, 1:]).item() * len(rows)
    model.train()
    return total / n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--vocab", type=int, default=2048)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="artifacts")
    p.add_argument("--results", default="results")
    a = p.parse_args()
    out, results = Path(a.out), Path(a.results)
    out.mkdir(exist_ok=True), results.mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"

    text = load_corpus()
    t0 = time.time()
    tok = BPETokenizer.train(text["train"], a.vocab)
    tok.save(out / "tokenizer.json")
    ids = {k: torch.tensor(tok.encode(v)) for k, v in text.items()}
    print(f"tokenised in {time.time() - t0:.0f}s:", {k: len(v) for k, v in ids.items()}, flush=True)

    model = GPT(len(tok), context=a.context).to(device)
    decay = [q for q in model.parameters() if q.dim() > 1]
    other = [q for q in model.parameters() if q.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    warmup, best, history, t0 = max(1, a.steps // 20), float("inf"), [], time.time()
    for step in range(1, a.steps + 1):
        progress = max(0.0, (step - warmup) / max(1, a.steps - warmup))
        lr = a.lr * min(step / warmup, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = get_batch(ids["train"], a.batch, a.context, device)
        with torch.autocast(device, torch.bfloat16, enabled=amp):
            logits = model(x)
        loss = cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, a.steps // 20) == 0:
            val = evaluate(model, ids["val"], a.context, device, amp, limit=256)
            history.append({"step": step, "train": round(loss.item(), 4), "val": round(val, 4)})
            print(history[-1], f"{time.time() - t0:.0f}s", flush=True)
            if val < best:
                best = val
                torch.save({"config": model.config, "state": model.state_dict()}, out / "model.pt")
    train_seconds = time.time() - t0

    model.load_state_dict(torch.load(out / "model.pt", map_location=device)["state"])
    test = evaluate(model, ids["test"], a.context, device, amp)
    train_list, test_list = ids["train"].tolist(), ids["test"].tolist()
    baselines = {f"{n}-gram": NGram(n, len(tok)).fit(train_list).loss(test_list) for n in (1, 2, 3, 5)}
    bytes_per_token = len(text["test"].encode()) / len(test_list)

    def row(nats):
        return {"nats_per_token": round(nats, 4), "perplexity": round(math.exp(nats), 2),
                "bits_per_byte": round(nats / math.log(2) / bytes_per_token, 3)}

    prompt = "def read_config(path):\n    "
    start = torch.tensor([tok.encode(prompt)], device=device)
    sample = tok.decode(generate(model, start, 120, temperature=0.7, top_p=0.9, seed=1)[0].tolist())
    report = {
        "test": {**{k: row(v) for k, v in baselines.items()}, "transformer": row(test)},
        "parameters": model.n_params(), "tokens": {k: len(v) for k, v in ids.items()},
        "train_seconds": round(train_seconds), "device": torch.cuda.get_device_name(0) if amp else "cpu",
        "python": platform.python_version(), "torch": torch.__version__,
        "args": {k: v for k, v in vars(a).items() if k not in ("out", "results")}, "history": history,
    }
    (results / "language_model.json").write_text(json.dumps(report, indent=2))
    (results / "sample.txt").write_text(sample, encoding="utf-8")
    print(json.dumps(report["test"], indent=2), "\n\n" + sample)


if __name__ == "__main__":
    main()
