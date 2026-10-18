"""build_api_reference.py — справочник API в Markdown из OpenAPI-спецификаций.

Источник истины по контракту — выгруженные спецификации сервисов
(`*/docs/api/*.openapi.json`). Скрипт превращает их в читаемый справочник
`docs/api-reference/`: по файлу на сервис (обзор, операции по группам,
параметры, тело запроса, ответы, схемы данных) и оглавление.

Только стандартная библиотека. Запуск из корня репозитория:

    .auref/bin/python docs/tools/build_api_reference.py           # пересобрать
    .auref/bin/python docs/tools/build_api_reference.py --check   # проверить актуальность

Порядок обновления после изменения API: правка описаний в коде сервиса →
`scripts/export_openapi.py` сервиса → этот скрипт.

Формат вывода — GitHub Flavored Markdown, совместимый с Pandoc (`-f gfm`):
якоря строятся по алгоритму GitHub, в ячейках таблиц нет переводов строк и
вертикальных черт.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "api-reference"

# (файл справочника, имя сервиса, спецификация, порт, назначение)
SERVICES = [
    ("portal.md", "Portal", "portal/docs/api/portal.openapi.json", 8080,
     "Оркестратор и единая точка входа: прогоны, эксперименты, исследования, "
     "калибровка, данные, экспертиза"),
    ("kwe.md", "KWE", "modules/KWE/docs/api/kwe.openapi.json", 8008,
     "Извлечение ключевых терминов, оценка методов, абляция"),
    ("kgs.md", "KGS", "modules/KGS/docs/api/kgs.openapi.json", 8010,
     "Генерация рефератов языковой моделью и итерационная правка"),
    ("tsm.md", "TSM", "modules/TSM/docs/api/tsm.openapi.json", 8020,
     "Диагностика качества, калибровка профилей, статистика экспертизы"),
]

METHODS = ("get", "post", "put", "patch", "delete")
LOCATIONS = {"path": "путь", "query": "запрос", "header": "заголовок",
             "cookie": "cookie"}
TYPE_NAMES = {"string": "строка", "integer": "целое", "number": "число",
              "boolean": "логическое", "null": "null", "object": "объект"}
# Стандартные английские описания FastAPI.
STOCK_TEXT = {"Successful Response": "Успешный ответ",
              "Validation Error": "Запрос не прошёл валидацию: тело ошибки "
                                  "перечисляет поля и причины"}


# ── Якоря и экранирование ────────────────────────────────────────────────
def slug(text: str) -> str:
    """Якорь заголовка по алгоритму GitHub (его же повторяет Pandoc gfm)."""
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def cell(text) -> str:
    """Текст для ячейки таблицы: одна строка, без вертикальных черт."""
    if text is None or text == "":
        return "—"
    text = re.sub(r"\s*\n\s*", " ", str(text)).strip()
    return text.replace("|", "/")


def code(value) -> str:
    return "`" + json.dumps(value, ensure_ascii=False) + "`"


def demote_headings(markdown: str, min_level: int) -> str:
    """Сдвинуть заголовки описания так, чтобы они вложились в раздел."""
    levels = [len(m.group(1)) for m in re.finditer(r"^(#{1,6}) ", markdown, re.M)]
    if not levels or min(levels) >= min_level:
        return markdown
    shift = min_level - min(levels)
    return re.sub(r"^(#{1,6}) ",
                  lambda m: "#" * min(6, len(m.group(1)) + shift) + " ",
                  markdown, flags=re.M)


# ── Типы и ограничения ───────────────────────────────────────────────────
def ref_name(ref: str) -> str:
    return ref.rsplit("/", 1)[-1]


def type_str(schema: dict) -> str:
    if not schema:
        return "любой"
    if "$ref" in schema:
        name = ref_name(schema["$ref"])
        return f"[{name}](#{slug(name)})"
    for key in ("anyOf", "oneOf"):
        if key in schema:
            nullable = any(v.get("type") == "null" for v in schema[key])
            parts = [type_str(v) for v in schema[key] if v.get("type") != "null"]
            text = " или ".join(dict.fromkeys(parts)) or "null"
            return f"{text} или null" if nullable else text
    if "allOf" in schema and len(schema["allOf"]) == 1:
        return type_str(schema["allOf"][0])
    if "const" in schema:
        return f"константа {code(schema['const'])}"
    kind = schema.get("type")
    if isinstance(kind, list):
        return " или ".join(type_str({**schema, "type": k}) for k in kind)
    if kind == "array":
        return f"массив ({type_str(schema.get('items', {}))})"
    if kind == "object":
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict) and extra:
            return f"объект (значения: {type_str(extra)})"
        return "объект"
    if schema.get("format") == "binary":
        return "файл"
    name = TYPE_NAMES.get(kind, kind or "любой")
    if schema.get("format"):
        name += f" ({schema['format']})"
    return name


def number(value) -> str:
    """1.0 → 1: pydantic отдаёт границы целых полей как float."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def constraints(schema: dict) -> str:
    branches = [schema] + [v for key in ("anyOf", "oneOf")
                           for v in schema.get(key, []) if v.get("type") != "null"]
    out: list[str] = []
    for b in branches:
        if "enum" in b:
            out.append("значения " + ", ".join(code(v) for v in b["enum"]))
        for key, sign in (("minimum", "≥"), ("exclusiveMinimum", ">"),
                          ("maximum", "≤"), ("exclusiveMaximum", "<")):
            if key in b:
                out.append(f"{sign} {number(b[key])}")
        if "minLength" in b:
            out.append(f"длина ≥ {b['minLength']}")
        if "maxLength" in b:
            out.append(f"длина ≤ {b['maxLength']}")
        if "minItems" in b:
            out.append(f"элементов ≥ {b['minItems']}")
        if "maxItems" in b:
            out.append(f"элементов ≤ {b['maxItems']}")
        if "pattern" in b:
            out.append(f"шаблон `{b['pattern']}`")
    return "; ".join(dict.fromkeys(out))


def describe(schema: dict) -> str:
    """Описание поля плюс ограничения — для последней колонки таблицы."""
    text = (schema.get("description") or "").strip()
    limits = constraints(schema)
    if limits:
        text = f"{text.rstrip('.')}. Ограничения: {limits}" if text else f"Ограничения: {limits}"
    return cell(text)


def default_str(schema: dict, required: bool) -> str:
    if required or "default" not in schema:
        return "—"
    return code(schema["default"])


# ── Рендер ───────────────────────────────────────────────────────────────
def fields_table(schema: dict) -> list[str]:
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    lines = ["| Поле | Тип | Обязательное | По умолчанию | Описание |",
             "|---|---|---|---|---|"]
    for name, prop in props.items():
        lines.append(f"| `{name}` | {cell(type_str(prop))} | "
                     f"{'да' if name in required else 'нет'} | "
                     f"{default_str(prop, name in required)} | {describe(prop)} |")
    return lines


def render_operation(method: str, path: str, op: dict) -> list[str]:
    title = f"{method.upper()} {path}"
    lines = [f"### `{title}`", ""]
    if op.get("summary"):
        lines += [f"**{op['summary'].strip()}**", ""]
    if op.get("deprecated"):
        lines += ["> **Устарело:** операция будет удалена.", ""]
    if op.get("description"):
        lines += [demote_headings(op["description"].strip(), 4), ""]

    params = op.get("parameters") or []
    if params:
        lines += ["**Параметры**", "",
                  "| Имя | Где | Тип | Обязательный | По умолчанию | Описание |",
                  "|---|---|---|---|---|---|"]
        for p in params:
            schema = p.get("schema") or {}
            merged = {**schema, "description": p.get("description")
                      or schema.get("description")}
            lines.append(
                f"| `{p['name']}` | {LOCATIONS.get(p.get('in'), p.get('in'))} | "
                f"{cell(type_str(schema))} | {'да' if p.get('required') else 'нет'} | "
                f"{default_str(schema, bool(p.get('required')))} | {describe(merged)} |")
        lines.append("")

    body = op.get("requestBody")
    if body:
        lines += ["**Тело запроса**" + (" (обязательно)" if body.get("required") else ""), ""]
        for media, content in (body.get("content") or {}).items():
            schema = content.get("schema") or {}
            lines.append(f"- `{media}`: {type_str(schema)}")
        lines.append("")

    responses = op.get("responses") or {}
    if responses:
        lines += ["**Ответы**", "", "| Код | Описание | Тело |", "|---|---|---|"]
        for status, resp in responses.items():
            bodies = []
            for media, content in (resp.get("content") or {}).items():
                schema = content.get("schema")
                if schema and media == "application/json":
                    bodies.append(type_str(schema))
                else:
                    bodies.append(f"`{media}`")
            text = resp.get("description")
            lines.append(f"| {status} | {cell(STOCK_TEXT.get(text, text))} | "
                         f"{cell(', '.join(bodies))} |")
        lines.append("")
    return lines


def render_schema(name: str, schema: dict) -> list[str]:
    lines = [f"### {name}", ""]
    if schema.get("description"):
        lines += [schema["description"].strip(), ""]
    if schema.get("properties"):
        lines += fields_table(schema) + [""]
    elif "enum" in schema:
        lines += ["Значения: " + ", ".join(code(v) for v in schema["enum"]), ""]
    else:
        lines += [f"Тип: {type_str(schema)}", ""]
    return lines


def operations(spec: dict):
    for path, item in spec.get("paths", {}).items():
        for method in METHODS:
            if method in item:
                yield method, path, item[method]


def render_service(filename: str, service: str, spec_rel: str, port: int,
                   spec: dict) -> str:
    info = spec.get("info", {})
    ops = list(operations(spec))
    schemas = spec.get("components", {}).get("schemas", {})

    lines = [
        f"# Справочник API: {service}",
        "",
        f"> Сгенерировано скриптом `docs/tools/build_api_reference.py` из "
        f"`{spec_rel}`. Не редактируйте вручную: измените описания в коде "
        f"сервиса, перевыгрузите спецификацию (`scripts/export_openapi.py`) и "
        f"запустите скрипт заново.",
        "",
        f"**{info.get('title', service)}** · версия `{info.get('version', '—')}` · "
        f"порт `{port}` · операций: {len(ops)} · схем данных: {len(schemas)}",
        "",
    ]
    if info.get("summary"):
        lines += [info["summary"].strip(), ""]
    servers = spec.get("servers") or []
    if servers:
        lines += ["Адреса:", ""]
        lines += [f"- `{s['url']}` — {s.get('description', '')}".rstrip(" —")
                  for s in servers]
        lines.append("")
    lines += ["Интерактивная документация работающего сервиса — `/docs` "
              "(Swagger UI), спецификация — `/openapi.json`.", ""]

    if info.get("description"):
        lines += ["## Обзор", "", demote_headings(info["description"].strip(), 3), ""]

    # Группы операций — в порядке тегов спецификации; без тега — «Прочее».
    tag_order = [t["name"] for t in spec.get("tags", [])]
    tag_desc = {t["name"]: t.get("description", "") for t in spec.get("tags", [])}
    groups: dict[str, list] = {}
    for method, path, op in ops:
        tag = (op.get("tags") or ["Прочее"])[0]
        groups.setdefault(tag, []).append((method, path, op))
    ordered = [t for t in tag_order if t in groups] + \
              sorted(t for t in groups if t not in tag_order)

    lines += ["## Операции", ""]
    for tag in ordered:
        lines.append(f"- **{tag}**")
        for method, path, op in groups[tag]:
            title = f"{method.upper()} {path}"
            summary = f" — {op['summary'].strip()}" if op.get("summary") else ""
            lines.append(f"  - [`{title}`](#{slug(title)}){summary}")
    lines.append("")

    for tag in ordered:
        lines += [f"## Группа «{tag}»", ""]
        if tag_desc.get(tag):
            lines += [tag_desc[tag].strip(), ""]
        for method, path, op in groups[tag]:
            lines += render_operation(method, path, op)

    if schemas:
        lines += ["## Схемы данных", ""]
        for name in sorted(schemas):
            lines += render_schema(name, schemas[name])

    return "\n".join(lines).rstrip() + "\n"


def render_index(stats: list[tuple]) -> str:
    lines = [
        "# Справочник API",
        "",
        "> Сгенерировано скриптом `docs/tools/build_api_reference.py` из "
        "OpenAPI-спецификаций сервисов. Не редактируйте вручную.",
        "",
        "Полный перечень операций каждого сервиса: параметры, тела запросов, "
        "ответы и схемы данных. Как пользоваться API и с чего начать — в "
        "[`API.md`](../../API.md); внешней системе достаточно API портала.",
        "",
        "| Сервис | Порт | Назначение | Операций | Схем | Справочник |",
        "|---|---|---|---|---|---|",
    ]
    for filename, service, port, purpose, n_ops, n_schemas in stats:
        lines.append(f"| **{service}** | {port} | {purpose} | {n_ops} | "
                     f"{n_schemas} | [{filename}]({filename}) |")
    lines += [
        "",
        "## Обновление",
        "",
        "После изменения API сервиса:",
        "",
        "```bash",
        ".auref/bin/python portal/scripts/export_openapi.py        # или scripts/export_openapi.py нужного модуля",
        ".auref/bin/python docs/tools/build_api_reference.py",
        "```",
        "",
        "Проверка, что справочник соответствует спецификациям (например, в CI):",
        "",
        "```bash",
        ".auref/bin/python docs/tools/build_api_reference.py --check",
        "```",
    ]
    return "\n".join(lines) + "\n"


def build() -> dict[Path, str]:
    files: dict[Path, str] = {}
    stats = []
    for filename, service, spec_rel, port, purpose in SERVICES:
        spec = json.loads((ROOT / spec_rel).read_text(encoding="utf-8"))
        files[OUT_DIR / filename] = render_service(filename, service, spec_rel,
                                                   port, spec)
        stats.append((filename, service, port, purpose,
                      len(list(operations(spec))),
                      len(spec.get("components", {}).get("schemas", {}))))
    files[OUT_DIR / "README.md"] = render_index(stats)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="не писать файлы, а проверить их актуальность")
    args = parser.parse_args()

    files = build()
    if args.check:
        stale = [p for p, text in files.items()
                 if not p.exists() or p.read_text(encoding="utf-8") != text]
        for p in stale:
            print(f"устарел: {p.relative_to(ROOT)}")
        if stale:
            print("Пересоберите: .auref/bin/python docs/tools/build_api_reference.py")
            return 1
        print("Справочник API актуален.")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
        print(f"записан: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
