"""Write new melodies with a trained checkpoint.

    python -m melody_transformer.sample checkpoints/baseline.pt --temperature 1.0 --count 3 --midi out/

Checkpoints from the training notebooks are on the repository's Releases page.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .midi import write_midi
from .model import Config, GPTLanguageModel


def load_checkpoint(path: Path | str, device: str = "cpu") -> tuple[GPTLanguageModel, list[str]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    fields = {k: cfg[k] for k in Config.__dataclass_fields__ if k in cfg}
    fields["vocab_size"] = len(ckpt["vocab"])
    model = GPTLanguageModel(Config(**fields))
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    return model.to(device).eval(), ckpt["vocab"]


@torch.no_grad()
def sample_melody(model: GPTLanguageModel, chars: list[str], temperature: float = 1.0,
                  max_tokens: int = 600, generator: torch.Generator | None = None) -> str:
    """Samples one melody: starts after a newline and stops at the next one."""
    stoi = {ch: i for i, ch in enumerate(chars)}
    device = next(model.parameters()).device
    idx = torch.tensor([[stoi["\n"]]], device=device)
    for _ in range(max_tokens):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        probs = F.softmax(logits[:, -1, :].float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator)
        if nxt.item() == stoi["\n"] and idx.shape[1] > 1:
            break
        idx = torch.cat((idx, nxt), dim=1)
    return "".join(chars[i] for i in idx[0, 1:].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--midi", type=Path, help="folder to write a .mid file for each melody")
    args = parser.parse_args()

    model, chars = load_checkpoint(args.checkpoint)
    gen = torch.Generator().manual_seed(args.seed)
    for i in range(args.count):
        melody = sample_melody(model, chars, args.temperature, generator=gen)
        print(melody)
        if args.midi:
            args.midi.mkdir(parents=True, exist_ok=True)
            write_midi(melody, args.midi / f"melody-{i + 1}.mid")


if __name__ == "__main__":
    main()
