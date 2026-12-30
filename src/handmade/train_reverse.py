"""Train the encoder-decoder to reverse a sequence of digits, then test it on unseen sequences."""
import argparse
import json
import random
from pathlib import Path

import torch

from .model import Seq2Seq, cross_entropy

PAD, START, END, FIRST = 0, 1, 2, 3  # digits are 3 to 12


def make_batch(size, rng, device, low=4, high=12):
    seqs = [[rng.randrange(10) + FIRST for _ in range(rng.randint(low, high))] for _ in range(size)]
    width = max(map(len, seqs))
    src = [s + [PAD] * (width - len(s)) for s in seqs]
    tgt_in = [[START] + s[::-1] + [PAD] * (width - len(s)) for s in seqs]
    tgt_out = [s[::-1] + [END] + [-100] * (width - len(s)) for s in seqs]
    return seqs, *(torch.tensor(t, device=device) for t in (src, tgt_in, tgt_out))


@torch.no_grad()
def exact_match(model, seqs, src, device):
    """Greedy decoding with no hints: the whole output, including its length, must be right."""
    model.eval()
    memory, mask = model.encode(src)
    out = torch.full((len(seqs), 1), START, device=device)
    for _ in range(src.shape[1] + 1):
        out = torch.cat((out, model.decode(out, memory, mask)[:, -1].argmax(-1, keepdim=True)), 1)
    model.train()
    rows = out[:, 1:].tolist()
    return sum(r[: len(s) + 1] == s[::-1] + [END] for r, s in zip(rows, seqs)) / len(seqs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--results", default="results")
    a = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Seq2Seq(vocab=FIRST + 10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_rng, seen = random.Random(0), set()
    for step in range(1, a.steps + 1):
        seqs, src, tgt_in, tgt_out = make_batch(128, train_rng, device)
        seen.update(map(tuple, seqs))
        loss = cross_entropy(model(src, tgt_in), tgt_out)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            print(step, round(loss.item(), 4), flush=True)
    results = {}
    for name, low, high in (("lengths 8-12 (seen in training)", 8, 12), ("lengths 13-16 (longer than trained)", 13, 16)):
        rng = random.Random(1)
        seqs, src, *_ = make_batch(2000, rng, device, low, high)
        keep = [i for i, s in enumerate(seqs) if tuple(s) not in seen]
        results[name] = {"exact_match": round(exact_match(model, [seqs[i] for i in keep], src[keep], device), 4),
                         "sequences": len(keep)}
    Path(a.results).mkdir(exist_ok=True)
    (Path(a.results) / "reverse.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
