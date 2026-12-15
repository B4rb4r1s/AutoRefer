"""Build the public and private halves of a 50-task synthetic fixture offline."""
import argparse
import json
from pathlib import Path

from src.accounting import digest
from src.api_task import ApiTask, diagnose


def obj(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def examples(i):
    string, integer, boolean = ({"type": k} for k in ("string", "integer", "boolean"))
    flag = i % 2 == 0
    yield ("Reserve a meeting room by name, attendee count and projector requirement.",
           f"Reserve room B{i} for {i + 2} attendees {'with' if flag else 'without'} a projector.",
           obj(room=string, seats=integer, projector=boolean),
           dict(room=f"B{i}", seats=i + 2, projector=flag))
    yield ("Create a calendar reminder. Use ISO dates and minutes before the event.",
           f"Remind me {5*i} minutes before Review {i} on March {i}, 2027.",
           obj(title=string, date=string, minutes_before=integer),
           dict(title=f"Review {i}", date=f"2027-03-{i:02}", minutes_before=5*i))
    yield ("Search a catalog using an ordered list of tags and a limit on results.",
           f"Look up tags topic-{i} then green in that order. Limit results to {20+i}.",
           obj(tags=dict(type="array", items=string), limit=integer),
           dict(tags=[f"topic-{i}", "green"], limit=20+i))
    yield ("Prepare an order with a shipping destination. Postal codes are strings.",
           f"Send {2*i} units to city Town{i}, postal code 00{i:03}.",
           obj(units=integer, destination=obj(city=string, postal_code=string)),
           dict(units=2*i, destination=dict(city=f"Town{i}", postal_code=f"00{i:03}")))
    yield ("Configure a sensor alert with a threshold in Celsius and a channel name.",
           f"Set the threshold to {i+10}.5 degrees Celsius on channel c{i}.",
           obj(threshold={"type": "number"}, channel=string),
           dict(threshold=i+10.5, channel=f"c{i}"))


def prepare(folder):
    public, references = [], {}
    for i in range(1, 11):
        for description, instruction, schema, answer in examples(i):
            task = ApiTask(id=f"api-{len(public)+1:03}", description=description,
                           instruction=instruction, parameters=schema)
            if diagnose(json.dumps(answer), schema)[0] != "valid":
                raise ValueError(f"Bad fixture {task.id}")
            public.append(task.model_dump_json())
            references[task.id] = dict(task_hash=digest(task.model_dump()), expected=answer)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "private").mkdir(mode=0o700)
    (folder / "public.jsonl").write_text("\n".join(public) + "\n", encoding="utf-8")
    (folder / "private" / "references.json").write_text(json.dumps(references), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
