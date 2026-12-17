"""Single-model pilot. This process only reads public tasks and writes results."""
import argparse
import json
from pathlib import Path

from .api_task import ApiTask, Series, parse, run_api_task
from .generator import OllamaGenerator
from .config import settings


class Smoke:
    id = "smoke"
    backend = "scripted"

    def generate(self, messages, decoding):
        # Exercise syntax recovery, missing fields and value mismatches.
        replies = ('{', '{}', '{"room":"X","seats":0,"projector":false}')
        return replies[messages[-1]["content"].count("\n")]


def pilot(source, output, *, model=None, budget=3, seed=2026, repeat=0, strategy="R0"):
    tasks = [ApiTask.model_validate(parse(line))
             for line in source.read_text(encoding="utf-8").splitlines()]
    if len(tasks) != 50 or len({task.id for task in tasks}) != 50:
        raise ValueError("Expected 50 distinct task ids")
    if type(budget) is not int or budget not in (1, 2, 3):
        raise ValueError("Pilot budget must be 1, 2 or 3")
    generator = OllamaGenerator(settings, model) if model else Smoke()
    manifest = Series.plan(tasks, generator.backend, generator.id, strategy, seed, repeat, budget)
    if output.exists():
        raise FileExistsError(output)
    with output.with_name(output.name + ".manifest.json").open("x", encoding="utf-8") as file:
        file.write(manifest.model_dump_json(indent=2))
    total = 0
    with output.open("x", encoding="utf-8") as stream:
        for task in tasks:
            result = run_api_task(generator, task, budget=budget, seed=seed, repeat=repeat, strategy=strategy)
            total += result["accounting"]["generation_requests"]
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
    return dict(tasks=len(tasks), model=generator.id, requests=total, limit=len(tasks)*budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ollama-model", dest="model", help="Enables live requests to Ollama")
    parser.add_argument("--budget", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--strategy", choices=("R0", "R1"), default="R0")
    print(json.dumps(pilot(**vars(parser.parse_args()))))
