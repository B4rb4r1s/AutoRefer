"""test_questionnaire.py — анкета эксперта в Markdown (§ 4.3.4).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_questionnaire.py

Главная проверка — round-trip: анкета отрисована, заполнена «как экспертом»,
разобрана обратно; значения обязаны совпасть. Плюс слепота (в файл не попадает
автоматическая оценка) и устойчивость разбора к правкам формата.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.expert import DEFAULT_CRITERIA, DEFAULT_DEFECTS  # noqa: E402
from src.questionnaire import (parse_markdown,  # noqa: E402
                               render_markdown)

ITEMS = [
    {"item_id": 11, "publication_title": "Самоуправление в организации",
     "original_text": "Полный текст статьи.\n\nВторой абзац оригинала.",
     "summary_text": "Реферат первой статьи.", "rating": None},
    {"item_id": 22, "publication_title": "Методы извлечения терминов",
     "original_text": "Текст второй статьи.",
     "summary_text": "Реферат второй статьи.",
     "rating": {"coherence": 4, "consistency": 5, "fluency": 3,
                "relevance": 2, "defects": ["copying"], "comment": "уже было"}},
]


def _render(**over):
    params = dict(study_id=7, expert_code="Э1", items=ITEMS,
                  criteria=DEFAULT_CRITERIA, defects=DEFAULT_DEFECTS,
                  study_label="пилот")
    params.update(over)
    return render_markdown(**params)


def _fill(text: str, item_id: int, scores: dict, defects=(), comment=None):
    """Заполнить анкету так, как это сделал бы эксперт в текстовом редакторе."""
    marker = f"<!-- item: {item_id} -->"
    start = text.index(marker)
    end = text.find("<!-- item:", start + 1)
    end = len(text) if end == -1 else end
    block = text[start:end]

    for key, value in scores.items():
        block = re.sub(rf"(\|[^|\n]*`{key}`[^|\n]*\|)([^|\n]*)\|",
                       rf"\1 {value} |", block)
    for code in defects:
        block = block.replace(f"- [ ] ", "- [ ] ")           # без изменений
        block = re.sub(rf"^- \[ \](?P<rest>[^`\n]*`{code}`)", r"- [x]\g<rest>",
                       block, flags=re.MULTILINE)
    if comment is not None:
        block = block.replace("**Комментарий:**\n\n\n",
                              f"**Комментарий:**\n\n{comment}\n")
    return text[:start] + block + text[end:]


# ── Рендер ────────────────────────────────────────────────────────────────

def test_render_contains_machine_markers():
    md = _render()
    assert "<!-- study: 7 -->" in md and "<!-- expert: Э1 -->" in md
    assert "<!-- item: 11 -->" in md and "<!-- item: 22 -->" in md
    # Ключи критериев и коды недостатков — для разбора.
    for crit in DEFAULT_CRITERIA:
        assert f"`{crit['key']}`" in md
    for defect in DEFAULT_DEFECTS:
        assert f"`{defect['code']}`" in md


def test_render_is_blind():
    """В анкете не должно быть ни диагноза, ни модели — оценивание слепое."""
    items = [dict(ITEMS[0], **{"diagnosis": {"class": "c4", "q": 0.42},
                               "model": "qwen2.5:7b-instruct",
                               "stratum": "c4", "role": "core"})]
    md = _render(items=items)
    for leak in ("c4", "0.42", "qwen", "diagnosis", "stratum", "role"):
        assert leak not in md, f"утечка в анкете: {leak}"


def test_render_prefills_existing_ratings():
    md = _render()
    # У второй позиции оценки уже стоят — файл отражает текущее состояние.
    assert re.search(r"\|\s*[^|\n]*`coherence`[^|\n]*\|\s*4\s*\|", md)
    assert "- [x]" in md and "уже было" in md


def test_render_original_modes():
    full = _render(original="full")
    assert "Полный текст статьи." in full

    none_mode = _render(original="none")
    assert "Полный текст статьи." not in none_mode
    assert "Реферат первой статьи." in none_mode      # реферат всегда есть

    long_item = [dict(ITEMS[0], original_text="я" * 5000)]
    short = _render(items=long_item, original="short")
    assert "текст сокращён" in short
    assert short.count("я") < 5000


def test_render_rejects_unknown_mode():
    try:
        _render(original="нет-такого")
    except ValueError:
        pass
    else:
        raise AssertionError("неизвестный режим оригинала должен отвергаться")


# ── Разбор ────────────────────────────────────────────────────────────────

def test_round_trip_preserves_answers():
    md = _render()
    filled = _fill(md, 11, {"coherence": 5, "consistency": 4, "fluency": 3,
                            "relevance": 2},
                   defects=["meaning_loss", "too_short"],
                   comment="потеряна постановка задачи")
    parsed = parse_markdown(filled)

    assert parsed["study_id"] == 7 and parsed["expert"] == "Э1"
    assert parsed["items_found"] == 2
    first = next(a for a in parsed["answers"] if a["item_id"] == 11)
    assert (first["coherence"], first["consistency"],
            first["fluency"], first["relevance"]) == (5, 4, 3, 2)
    assert set(first["defects"]) == {"meaning_loss", "too_short"}
    assert first["comment"] == "потеряна постановка задачи"

    # Предзаполненная позиция читается без правок — значения сохранились.
    second = next(a for a in parsed["answers"] if a["item_id"] == 22)
    assert second["coherence"] == 4 and second["relevance"] == 2
    assert second["defects"] == ["copying"] and second["comment"] == "уже было"


def test_unfilled_items_are_skipped():
    md = _render(items=[ITEMS[0]])          # без оценок и отметок
    parsed = parse_markdown(md)
    assert parsed["items_found"] == 1
    assert parsed["answers"] == [], "пустую позицию не нужно писать в БД"


def test_parse_tolerates_edited_wording():
    """Формулировки можно переписать — разбор держится на ключах."""
    md = _fill(_render(), 11, {"coherence": 3})
    md = md.replace("Связность изложения", "Насколько связно изложено")
    md = md.replace("# Экспертная оценка рефератов", "# Анкета")
    parsed = parse_markdown(md)
    first = next(a for a in parsed["answers"] if a["item_id"] == 11)
    assert first["coherence"] == 3


def test_parse_accepts_cyrillic_check_mark():
    md = _render().replace("- [ ] дословное копирование", "- [х] дословное копирование")
    parsed = parse_markdown(md)
    first = next(a for a in parsed["answers"] if a["item_id"] == 11)
    assert "copying" in first["defects"], "русская «х» в чек-боксе — частый случай"


def test_parse_ignores_out_of_range_and_garbage():
    md = _render(items=[ITEMS[0]])
    md = re.sub(r"(\|[^|\n]*`coherence`[^|\n]*\|)([^|\n]*)\|", r"\1 9 |", md)
    md = re.sub(r"(\|[^|\n]*`fluency`[^|\n]*\|)([^|\n]*)\|", r"\1 не знаю |", md)
    md = re.sub(r"(\|[^|\n]*`relevance`[^|\n]*\|)([^|\n]*)\|", r"\1 3 |", md)
    parsed = parse_markdown(md)
    answer = parsed["answers"][0]
    assert answer["coherence"] is None, "оценка вне шкалы игнорируется"
    assert answer["fluency"] is None
    assert answer["relevance"] == 3


def test_parse_empty_text():
    parsed = parse_markdown("совсем не анкета")
    assert parsed["answers"] == [] and parsed["items_found"] == 0
    assert parsed["study_id"] is None and parsed["expert"] is None


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
