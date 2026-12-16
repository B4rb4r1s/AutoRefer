"""One paired summary comparison. Separate from the three-request JSON pilot."""
import argparse
import json
from pathlib import Path

from src.comparison import BUDGETS, run_comparison
from src.config import settings
from src.generator import DummyGenerator, OllamaGenerator
from src.modes import resolve_run_config
from src.schemas import IterateRequest
from src.tsm_client import DummyTSMClient, HttpTSMClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("article", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ollama-model", help="Enables live Ollama and TSM requests")
    parser.add_argument("--profile")
    parser.add_argument("--revision", help="Frozen TSM profile revision for the entire series")
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=5)
    parser.add_argument("--strategy", choices=("R0", "R1"), default="R0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    if args.ollama_model and not (args.profile and args.revision):
        parser.error("--profile and --revision are required for live TSM")
    run = resolve_run_config(IterateRequest(
        original_text=args.article.read_text(encoding="utf-8"), mode="E3", t_max=5,
        selection_strategy=args.strategy, seed=args.seed, repeat=args.repeat,
        expected_revision=args.revision, profile_id=args.profile or "dummy", think=False, num_ctx=8192))
    if args.ollama_model:
        generator = OllamaGenerator(settings, args.ollama_model)
        tsm = HttpTSMClient(settings.tsm_url)
    else:
        generator, tsm = DummyGenerator(), DummyTSMClient()
    with args.output.open("x", encoding="utf-8") as file:
        result = run_comparison(generator, tsm, run, args.budget)
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(result.get("slice_costs", result.get("error"))))
    if not result["comparable"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
