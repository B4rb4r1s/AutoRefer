"""test_prompt.py — тесты шаблона запроса T(d,K,θ) Ф2 (без модели).

Запуск (plain-скрипт):
    ./.auref/bin/python modules/KGS/tests/test_prompt.py

Проверяет сборку [system, user], отбор первых k терминов, формат f (FMT_NONE →
без терминов), целевую длину s (из θ или дефолт инструкции), переопределение
пользовательской «шапки» (θ.user_template) и режим ревизии E5.
"""

from __future__ import annotations

import sys
from pathlib import Path

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

from src.prompt import build_prompt, build_revise_prompt  # noqa: E402
from src.registries import INSTRUCTIONS, INSTRUCTIONS_EN  # noqa: E402
from src.schemas import Theta  # noqa: E402

_KWS = [f"kw{i}" for i in range(20)]
_DOC = "Полный текст научной статьи про метод и результаты исследования."


def test_build_prompt_english():
    # lang=en → английская системная инструкция и «шапка», без КС (EN — без терминов).
    msgs = build_prompt(Theta(), _DOC, [], lang="en")
    assert msgs[0]["content"] == INSTRUCTIONS_EN["INSTR_NEUTRAL"]
    assert "in English" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "Write an abstract" in user and "in English" in user
    assert _DOC in user
    assert "Ключевые термины" not in user       # русских блоков нет


def test_english_keywords_format():
    # Формат f тоже английский (для паритета), если термины всё же переданы.
    msgs = build_prompt(Theta(k=5, fmt="FMT_LIST"), _DOC, _KWS, lang="en")
    user = msgs[1]["content"]
    assert "Key terms of the article" in user and "kw0" in user
    assert "Ключевые термины" not in user


def test_english_revise_prompt():
    msgs = build_revise_prompt(Theta(), _DOC, [], "Prior draft abstract.", lang="en")
    assert "Refine the draft abstract" in msgs[1]["content"]


def test_build_prompt_basic():
    msgs = build_prompt(Theta(), _DOC, _KWS)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == INSTRUCTIONS["INSTR_NEUTRAL"]
    user = msgs[1]["content"]
    assert "150" in user                       # дефолтная длина INSTR_NEUTRAL
    assert _DOC in user
    assert "Ключевые термины статьи" in user    # рендер FMT_LIST
    assert "kw0" in user


def test_k_limit_selects_first_k():
    msgs = build_prompt(Theta(k=5, fmt="FMT_LIST"), _DOC, _KWS)
    user = msgs[1]["content"]
    assert "kw4" in user          # первые 5 (kw0..kw4)
    assert "kw5" not in user      # kw5.. отброшены
    assert "kw19" not in user


def test_fmt_none_has_no_keywords():
    msgs = build_prompt(Theta(fmt="FMT_NONE"), _DOC, _KWS)
    user = msgs[1]["content"]
    assert "Ключевые термины" not in user
    assert "kw0" not in user


def test_glossary_multiline():
    msgs = build_prompt(Theta(fmt="FMT_GLOSSARY", k=5), _DOC, _KWS)
    user = msgs[1]["content"]
    assert "Глоссарий" in user
    assert "- kw0" in user and "- kw4" in user


def test_target_words_from_theta_and_default():
    # Явная длина из θ.
    assert "120" in build_prompt(Theta(target_words=120), _DOC, _KWS)[1]["content"]
    # Дефолт инструкции: INSTR_CONCISE → 100.
    msgs = build_prompt(Theta(instruction="INSTR_CONCISE", target_words=None), _DOC, _KWS)
    assert "100" in msgs[1]["content"]


def test_custom_instruction_and_format():
    th = Theta(instruction_text="Своя инструкция.",
               format_template="Понятия: {keywords}.", k=5)
    msgs = build_prompt(th, _DOC, _KWS)
    assert msgs[0]["content"] == "Своя инструкция."          # override ι
    assert "Понятия: kw0; kw1; kw2; kw3; kw4." in msgs[1]["content"]  # override f


def test_user_template_overrides_head():
    th = Theta(user_template="Кратко перескажи в {target_words} слов.\n{document}")
    msgs = build_prompt(th, _DOC, _KWS, lang="en")
    user = msgs[1]["content"]
    assert user.startswith("Кратко перескажи в 150 слов.")   # s подставлен
    assert _DOC in user
    assert "Write an abstract" not in user               # штатная шапка вытеснена


def test_user_template_appends_document_when_missing():
    th = Theta(user_template="Одно предложение. Никаких {фигурных} вольностей.")
    user = build_prompt(th, _DOC, [], lang="en")[1]["content"]
    assert _DOC in user                                  # документ дописан в конец
    assert "{фигурных}" in user                          # чужие скобки не ломают


def test_aspect_with_english_custom_template():
    theta = Theta(instruction_text="Custom instructions.", user_template="Summarize:\n{document}")
    system, user = build_prompt(theta, _DOC, [], lang="en", aspect="Welding")
    assert system["content"].startswith("Custom instructions.")
    assert "If it contains no information about that area" in system["content"]
    assert 'Subject area: "Welding"' in user["content"]
    assert f"Summarize:\n{_DOC}" in user["content"]


def test_user_template_ignored_in_revise():
    th = Theta(user_template="Своя шапка без черновика.")
    user = build_revise_prompt(th, _DOC, [], previous_summary="Черновик.")[1]["content"]
    assert "Черновик." in user and "Своя шапка" not in user


def test_revise_prompt():
    draft = "Предыдущий черновик реферата."
    msgs = build_revise_prompt(Theta(), _DOC, _KWS, previous_summary=draft)
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert draft in user and _DOC in user
    assert "черновик" in user.lower()


def test_revise_prompt_rejects_empty_draft():
    for bad in ("", "   "):
        try:
            build_revise_prompt(Theta(), _DOC, _KWS, previous_summary=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("ожидался ValueError на пустом черновике")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
