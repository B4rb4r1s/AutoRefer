"""questionnaire.py — анкета эксперта в Markdown (§ 4.3.4).

Зачем: экспертиза не должна зависеть от того, поднят ли стенд. Анкета
выгружается обычным Markdown-файлом — его можно прочитать где угодно, отправить
почтой, распечатать и приложить к диссертации как документ «что именно
спрашивали у экспертов».

Формат рассчитан **и на человека, и на разбор машиной**, чтобы заполненную
анкету не пришлось перебивать руками (это как раз главный источник ошибок):

- позиция помечена невидимым комментарием ``<!-- item: 42 -->`` — при рендере
  Markdown он не виден, но однозначно связывает ответ с рефератом;
- оценки — обычная таблица, ключ критерия указан в обратных кавычках, поэтому
  формулировку можно переписать, не сломав разбор;
- недостатки — стандартные чек-боксы ``- [x]`` с кодом в обратных кавычках;
- комментарий — свободный текст после явного заголовка.

Диагноз (класс, Q, модель) в анкету НЕ попадает: оценивание остаётся слепым.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence

# Метки, по которым разбирается заполненный файл. Меняются вместе с рендером.
_ITEM_RE = re.compile(r"<!--\s*item:\s*(\d+)\s*-->")
_STUDY_RE = re.compile(r"<!--\s*study:\s*(\d+)\s*-->")
_EXPERT_RE = re.compile(r"<!--\s*expert:\s*(.+?)\s*-->")
_SCORE_RE = re.compile(r"^\|[^|]*`(?P<key>[a-z_]+)`[^|]*\|(?P<value>[^|]*)\|",
                       re.MULTILINE)
_DEFECT_RE = re.compile(r"^[-*]\s*\[(?P<mark>[ xXхХ])\][^`\n]*`(?P<code>[\w-]+)`",
                        re.MULTILINE)
_COMMENT_RE = re.compile(r"\*\*Комментарий[^*]*\*\*\s*(?P<text>.*?)\s*$",
                         re.DOTALL)

SCORE_KEYS = ("coherence", "consistency", "fluency", "relevance")
ORIGINAL_MODES = ("full", "short", "none")
SHORT_LIMIT = 3000


def render_markdown(
    *,
    study_id: int,
    expert_code: str,
    items: Sequence[dict],
    criteria: Sequence[dict],
    defects: Sequence[dict],
    study_label: Optional[str] = None,
    original: str = "full",
) -> str:
    """Собрать анкету для одного эксперта в порядке его предъявления.

    ``items`` — записи из `db.expert_worklist` (тексты + уже выставленные
    оценки этого эксперта; они подставляются в анкету, чтобы файл отражал
    текущее состояние и его можно было дозаполнить).
    """
    if original not in ORIGINAL_MODES:
        raise ValueError(f"original: {' | '.join(ORIGINAL_MODES)}")

    lines: list[str] = [
        f"<!-- study: {study_id} -->",
        f"<!-- expert: {expert_code} -->",
        "",
        f"# Экспертная оценка рефератов — {study_label or f'исследование №{study_id}'}",
        "",
        f"**Эксперт:** {expert_code}  ",
        f"**Позиций:** {len(items)}",
        "",
        "## Как заполнять",
        "",
        "1. Прочитайте документ и реферат к нему.",
        "2. В таблице оценок поставьте цифру от 1 до 5 в столбце «Оценка» "
        "(1 — плохо, 5 — отлично).",
        "3. Отметьте замеченные недостатки, поставив `x` в квадратных скобках: "
        "`- [x]`.",
        "4. При желании добавьте комментарий.",
        "",
        # Пример метки намеренно БЕЗ номера: иначе строка инструкции сама
        # распозналась бы как позиция анкеты.
        "Служебные пометки вида `<!-- item: … -->` не трогайте — по ним "
        "ответы возвращаются в систему. Порядок позиций менять не нужно.",
        "",
        "### Критерии",
        "",
    ]
    for crit in criteria:
        title = crit.get("title") or crit.get("key")
        lines.append(f"- **{title}**")
    lines += ["", "---", ""]

    for number, item in enumerate(items, start=1):
        lines += _render_item(number, item, criteria, defects, original)

    lines += ["", "*Конец анкеты. Сохраните файл и верните его организатору.*", ""]
    return "\n".join(lines)


def _render_item(number: int, item: dict, criteria: Sequence[dict],
                 defects: Sequence[dict], original: str) -> list[str]:
    rating = item.get("rating") or {}
    marked = set(rating.get("defects") or [])
    title = item.get("publication_title") or "без названия"

    lines = [
        f"<!-- item: {item['item_id']} -->",
        f"## Позиция {number}",
        "",
        f"**Документ:** {title}",
        "",
    ]

    text = (item.get("original_text") or "").strip()
    if original == "full" and text:
        lines += ["<details><summary>Текст документа</summary>", "",
                  _quote(text), "", "</details>", ""]
    elif original == "short" and text:
        shortened = text[:SHORT_LIMIT]
        suffix = " …(текст сокращён)" if len(text) > SHORT_LIMIT else ""
        lines += ["<details><summary>Текст документа (фрагмент)</summary>", "",
                  _quote(shortened + suffix), "", "</details>", ""]

    lines += ["**Реферат для оценки:**", "",
              _quote((item.get("summary_text") or "").strip()), ""]

    lines += ["| Критерий | Оценка (1–5) |", "| --- | --- |"]
    for crit in criteria:
        key = crit.get("key")
        label = crit.get("title") or key
        value = rating.get(key)
        lines.append(f"| {label} `{key}` | {value if value is not None else ''} |")
    lines.append("")

    if defects:
        lines.append("**Замеченные недостатки:**")
        lines.append("")
        for defect in defects:
            code = defect.get("code")
            mark = "x" if code in marked else " "
            lines.append(f"- [{mark}] {defect.get('title') or code} `{code}`")
        lines.append("")

    lines += ["**Комментарий:**", "", (rating.get("comment") or ""), "", "---", ""]
    return lines


def _quote(text: str) -> str:
    """Текст цитатой — в Markdown видно, где кончается документ."""
    if not text:
        return "> *(текст недоступен)*"
    return "\n".join("> " + line if line else ">"
                     for line in text.splitlines())


# ────────────────────────────────────────────────────────────────────────
# Разбор заполненной анкеты
# ────────────────────────────────────────────────────────────────────────

def parse_markdown(text: str) -> dict:
    """Разобрать заполненную анкету.

    Возвращает ``{study_id, expert, answers}``; ``answers`` — список
    ``{item_id, coherence, …, defects, comment}`` только для позиций, где
    эксперт хоть что-то отметил. Форматирование (заголовки, пояснения,
    порядок) можно править — разбор опирается только на служебные метки.
    """
    study_match = _STUDY_RE.search(text)
    expert_match = _EXPERT_RE.search(text)

    blocks = _split_items(text)
    answers = []
    for item_id, block in blocks:
        answer = _parse_block(item_id, block)
        if answer is not None:
            answers.append(answer)

    return {
        "study_id": int(study_match.group(1)) if study_match else None,
        "expert": expert_match.group(1).strip() if expert_match else None,
        "answers": answers,
        "items_found": len(blocks),
    }


def _split_items(text: str) -> list[tuple[int, str]]:
    matches = list(_ITEM_RE.finditer(text))
    blocks = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        blocks.append((int(match.group(1)), text[start:end]))
    return blocks


def _parse_block(item_id: int, block: str) -> Optional[dict]:
    scores: dict = {}
    for match in _SCORE_RE.finditer(block):
        key = match.group("key")
        if key not in SCORE_KEYS:
            continue
        value = _parse_score(match.group("value"))
        if value is not None:
            scores[key] = value

    defects = [m.group("code") for m in _DEFECT_RE.finditer(block)
               if m.group("mark").strip()]

    comment_match = _COMMENT_RE.search(block)
    comment = None
    if comment_match:
        # Отсекаем разделитель позиции и служебные хвосты.
        raw = comment_match.group("text").split("---")[0].strip()
        comment = raw or None

    if not scores and not defects and not comment:
        return None            # позиция не заполнена — не трогаем её в БД
    return {"item_id": item_id, "defects": defects, "comment": comment,
            **{key: scores.get(key) for key in SCORE_KEYS}}


def _parse_score(cell: str) -> Optional[int]:
    """Цифра 1–5 из ячейки; пустая ячейка и мусор игнорируются."""
    match = re.search(r"[1-5]", cell)
    if not match:
        return None
    return int(match.group(0))


# ────────────────────────────────────────────────────────────────────────
# Анкета ранжирования (kind='ranking')
# ────────────────────────────────────────────────────────────────────────

_CAND_RE = re.compile(r"<!--\s*cand:\s*(\d+)\s*-->")
_RANK_RE = re.compile(r"\*\*Ранг[^:]*:\*\*\s*(?P<rank>\d+)")


def render_ranking_markdown(
    *, study_id: int, expert_code: str, items: Sequence[dict],
    study_label: Optional[str] = None,
) -> str:
    """Анкета ранжирования: на документ — набор рефератов с полем «Ранг».

    ``items`` — из `db.ranking_worklist` (документы с кандидатами в порядке
    предъявления этого эксперта; кандидаты помечены cand_id и slot, без модели
    и оценки). Ранг проставляется числом (1 — лучший); одинаковые числа —
    ничья (два реферата равного качества).
    """
    lines = [
        f"<!-- study: {study_id} -->",
        f"<!-- expert: {expert_code} -->",
        f"<!-- kind: ranking -->",
        "",
        f"# Ранжирование рефератов — {study_label or f'исследование №{study_id}'}",
        "",
        f"**Эксперт:** {expert_code}  ",
        f"**Документов:** {len(items)}",
        "",
        "## Как заполнять",
        "",
        "К каждому документу дано несколько рефератов. Проставьте им **ранг**: "
        "`1` — лучший, дальше по убыванию качества. Если два реферата "
        "неразличимы по качеству, поставьте им **одинаковый** ранг.",
        "",
        "Служебные пометки `<!-- cand: … -->` не трогайте — по ним ответы "
        "возвращаются в систему.",
        "",
        "---",
        "",
    ]
    for number, item in enumerate(items, start=1):
        lines += _render_ranking_item(number, item)
    lines += ["", "*Конец анкеты. Сохраните файл и верните его организатору.*", ""]
    return "\n".join(lines)


def _render_ranking_item(number: int, item: dict) -> list[str]:
    ranks = item.get("ranks") or {}
    title = item.get("publication_title") or "без названия"
    lines = [f"<!-- item: {item['item_id']} -->",
             f"## Документ {number}: {title}", ""]

    text = (item.get("original_text") or "").strip()
    if text:
        shortened = text[:SHORT_LIMIT]
        suffix = " …(текст сокращён)" if len(text) > SHORT_LIMIT else ""
        lines += ["<details><summary>Текст документа</summary>", "",
                  _quote(shortened + suffix), "", "</details>", ""]

    for letter_index, cand in enumerate(item.get("candidates") or []):
        label = chr(ord("А") + letter_index) if letter_index < 32 else str(letter_index + 1)
        current = ranks.get(str(cand["cand_id"]))
        lines += [
            f"<!-- cand: {cand['cand_id']} -->",
            f"### Реферат {label}", "",
            _quote((cand.get("summary_text") or "").strip()), "",
            f"**Ранг (1 — лучший):** {current if current is not None else ''}", "",
        ]
    lines += ["---", ""]
    return lines


def parse_ranking_markdown(text: str) -> dict:
    """Разобрать заполненную ranking-анкету.

    Возвращает ``{study_id, expert, answers}``; ``answers`` —
    ``[{item_id, ranks:{cand_id: ранг}}]`` только для документов, где проставлен
    хоть один ранг. Разбор опирается на метки item/cand, форматирование можно
    править.
    """
    study_match = _STUDY_RE.search(text)
    expert_match = _EXPERT_RE.search(text)

    answers = []
    for item_id, block in _split_items(text):
        ranks = _parse_ranking_block(block)
        if ranks:
            answers.append({"item_id": item_id, "ranks": ranks})

    return {
        "study_id": int(study_match.group(1)) if study_match else None,
        "expert": expert_match.group(1).strip() if expert_match else None,
        "answers": answers,
        "items_found": len(_split_items(text)),
    }


def _parse_ranking_block(block: str) -> dict:
    """Ранги кандидатов документа: {cand_id: ранг} по меткам cand + полю «Ранг»."""
    ranks = {}
    cand_matches = list(_CAND_RE.finditer(block))
    for index, match in enumerate(cand_matches):
        cand_id = match.group(1)
        start = match.end()
        end = cand_matches[index + 1].start() if index + 1 < len(cand_matches) else len(block)
        rank_match = _RANK_RE.search(block[start:end])
        if rank_match:
            ranks[cand_id] = int(rank_match.group("rank"))
    return ranks


def apply_ranking_answers(db, study_id: int, expert_code: str,
                          answers: Iterable[dict]) -> dict:
    """Записать разобранные упорядочения тем же путём, что и веб-интерфейс."""
    applied = skipped = 0
    for answer in answers:
        ok = db.save_expert_ranking(study_id, expert_code, answer["item_id"],
                                    ranks=answer.get("ranks") or {}, comment=None)
        applied += 1 if ok else 0
        skipped += 0 if ok else 1
    return {"applied": applied, "skipped": skipped}


def apply_answers(db, study_id: int, expert_code: str,
                  answers: Iterable[dict]) -> dict:
    """Записать разобранные ответы (тем же путём, что и веб-интерфейс)."""
    applied = skipped = 0
    for answer in answers:
        ok = db.save_expert_rating(
            study_id, expert_code, answer["item_id"],
            scores={key: answer.get(key) for key in SCORE_KEYS},
            defects=answer.get("defects") or [],
            comment=answer.get("comment"))
        if ok:
            applied += 1
        else:
            skipped += 1                 # позиция не из этого исследования
    return {"applied": applied, "skipped": skipped}
