from pathlib import Path

import pytest
import torch

from melody_transformer.model import BASELINE, EXTENDED, GPTLanguageModel

ORIGINAL = Path(__file__).resolve().parent.parent / "original"


def test_parameter_counts_match_the_report():
    assert GPTLanguageModel(BASELINE).num_parameters() == 10_749_710
    assert GPTLanguageModel(EXTENDED).num_parameters() == 25_353_230


def load_original(script: str) -> dict:
    """Runs a submitted script's definitions (everything before training starts)."""
    source = (ORIGINAL / script).read_text()
    head = source.split("# Initialize model")[0]
    namespace = {"__file__": str(ORIGINAL / script), "__name__": "original"}
    exec(compile(head, script, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("script, cfg", [("Part1Task1.py", BASELINE), ("Part1Task2.py", EXTENDED)])
def test_same_network_as_the_submitted_scripts(script, cfg):
    ns = load_original(script)
    torch.manual_seed(0)
    original = ns["GPTLanguageModel"]().eval()
    ours = GPTLanguageModel(cfg).eval()

    assert {k: v.shape for k, v in original.state_dict().items()} == {
        k: v.shape for k, v in ours.state_dict().items()
    }
    ours.load_state_dict(original.state_dict())
    x = torch.randint(0, cfg.vocab_size, (2, 40))
    with torch.no_grad():
        assert torch.allclose(original(x)[0], ours(x)[0], atol=1e-5)


@pytest.fixture(scope="module")
def tiny():
    from dataclasses import replace

    torch.manual_seed(0)
    return GPTLanguageModel(replace(BASELINE, n_embd=32, n_head=4, n_layer=2, block_size=64)).eval()


def test_attention_cannot_see_the_future(tiny):
    x = torch.randint(0, 14, (1, 30))
    y = x.clone()
    y[0, 20:] = (y[0, 20:] + 3) % 14  # change only later tokens
    with torch.no_grad():
        a, b = tiny(x)[0], tiny(y)[0]
    assert torch.allclose(a[0, :20], b[0, :20], atol=1e-6)
    assert not torch.allclose(a[0, 20:], b[0, 20:])


def test_untrained_loss_is_close_to_a_uniform_guess(tiny):
    x = torch.randint(0, 14, (4, 64))
    with torch.no_grad():
        _, loss = tiny(x, x)
    assert abs(loss.item() - torch.log(torch.tensor(14.0)).item()) < 0.1


def test_a_few_steps_of_training_reduce_the_loss(corpus, tiny):
    from copy import deepcopy

    model = deepcopy(tiny).train()
    train, _ = corpus.tensors()
    torch.manual_seed(1)
    ix = torch.randint(len(train) - 65, (16,))
    x = torch.stack([train[i:i + 64] for i in ix])
    y = torch.stack([train[i + 1:i + 65] for i in ix])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.7
