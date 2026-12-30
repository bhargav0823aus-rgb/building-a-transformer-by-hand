import torch

from handmade.model import GPT, Seq2Seq, cross_entropy
from handmade.ngram import NGram
from handmade.sample import filter_logits, generate


def tiny():
    torch.manual_seed(0)
    return GPT(vocab=50, d=32, layers=2, heads=4, context=32, dropout=0.0).eval()


def test_future_tokens_cannot_change_the_past():
    model, ids = tiny(), torch.randint(50, (1, 20))
    changed = ids.clone()
    changed[0, 12:] = torch.randint(50, (8,))
    assert torch.allclose(model(ids)[:, :12], model(changed)[:, :12], atol=1e-6)


def test_cache_gives_the_same_logits_and_text():
    model, ids = tiny(), torch.randint(50, (2, 10))
    caches = model.new_cache()
    steps = torch.cat([model(ids[:, :4], caches)] + [model(ids[:, i:i + 1], caches) for i in range(4, 10)], 1)
    assert torch.allclose(model(ids), steps, atol=1e-5)
    assert torch.equal(generate(model, ids, 15, temperature=0), generate(model, ids, 15, temperature=0, use_cache=False))


def test_padding_does_not_change_the_answer():
    torch.manual_seed(0)
    model = Seq2Seq(vocab=13).eval()
    src, tgt = torch.tensor([[5, 6, 7]]), torch.tensor([[1, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0]])
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)


def test_cross_entropy_matches_pytorch():
    logits, targets = torch.randn(4, 9, 50), torch.randint(50, (4, 9))
    targets[0, 5:] = -100
    ref = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
    assert torch.allclose(cross_entropy(logits, targets), ref)


def test_can_memorise_one_batch():
    model = tiny().train()
    ids = torch.randint(50, (4, 17))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(250):
        loss = cross_entropy(model(ids[:, :-1]), ids[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_top_k_and_top_p():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert torch.isfinite(filter_logits(logits, top_k=2)).tolist() == [[True, True, False, False]]
    assert torch.isfinite(filter_logits(logits, top_p=0.7)).tolist() == [[True, True, False, False]]
    assert torch.isfinite(filter_logits(logits, top_p=0.01)).tolist() == [[True, False, False, False]]


def test_ngram_probabilities_sum_to_one():
    model = NGram(3, vocab=6).fit([0, 1, 2, 0, 1, 3, 0, 1, 2, 4])
    for context in ([0, 1], [5, 5], [2, 0]):
        assert abs(sum(model.prob(context, t) for t in range(6)) - 1) < 1e-9
