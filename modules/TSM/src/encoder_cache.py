"""Inspect the Hub cache without loading weights or contacting Hugging Face."""
import json
import os
from pathlib import Path

STANDARD_ENCODERS = {"ai-forever/ruRoberta-large", "cointegrated/rubert-tiny2"}


def _complete(snapshot: Path) -> bool:
    def present(name: str) -> bool:
        path = snapshot / name
        return path.is_file() and path.stat().st_size > 0

    if not present("config.json"):
        return False
    if not (any(present(name) for name in ("tokenizer.json", "vocab.txt", "spiece.model",
                                            "sentencepiece.bpe.model", "tokenizer.model"))
            or (present("vocab.json") and present("merges.txt"))):
        return False
    for weights in ("model.safetensors", "pytorch_model.bin"):
        if present(weights):
            return True
        index = snapshot / (weights + ".index.json")
        if index.is_file():
            shards = json.loads(index.read_text())["weight_map"].values()
            if shards and all(present(name) for name in set(shards)):
                return True
    return False


def local_encoders() -> set[str]:
    home = Path(os.environ.get("HF_HOME") or
                Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface")
    hub = Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or home / "hub")
    found = set()
    for repo in hub.glob("models--*"):
        try:
            revision = (repo / "refs/main").read_text().strip()
            if revision and _complete(repo / "snapshots" / revision):
                found.add(repo.name.removeprefix("models--").replace("--", "/"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # Incomplete download, broken link or unfinished shard index.
    return found
