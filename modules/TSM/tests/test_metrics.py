"""test_metrics.py — базовые метрики Ф2 (бриф §3).

Запуск (нужен pymorphy3; BERTScore подменяется, torch НЕ требуется):
    ./.auref/bin/python modules/TSM/tests/test_metrics.py

Покрывает: ROUGE-L precision (тождество=1, эффект лемматизации, пустой реферат),
сжатие в символах, сборку compute_metrics в RawMetrics.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_TSM_ROOT = Path(__file__).resolve().parents[1]
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from src import metrics as M  # noqa: E402
from src.schemas import RawMetrics  # noqa: E402


def test_rouge_l_precision_identical():
    p = M.rouge_l_precision("машинное обучение", "машинное обучение")
    assert abs(p - 1.0) < 1e-12, p


def test_rouge_l_precision_summary_subset():
    # Все леммы реферата лежат в оригинале по порядку → precision = 1.
    p = M.rouge_l_precision("Кошки сидят на окне", "кошка сидит")
    assert abs(p - 1.0) < 1e-12, p


def test_rouge_l_precision_partial():
    p = M.rouge_l_precision("нейронные сети обучаются", "нейронные сети растут")
    # LCS=2 (нейронный, сеть), |реферат|=3 → 2/3.
    assert abs(p - 2.0 / 3.0) < 1e-9, p


def test_lemmatization_changes_result():
    lemmatized = M.rouge_l_precision("Кошки сидят", "кошка сидит", lemmatize=True)
    raw = M.rouge_l_precision("Кошки сидят", "кошка сидит", lemmatize=False)
    assert lemmatized == 1.0 and raw < lemmatized, (lemmatized, raw)


def test_rouge_l_empty_summary():
    assert M.rouge_l_precision("любой текст", "") == 0.0
    assert M.rouge_l_precision("", "любой текст") == 0.0


def test_compression_ratio_chars():
    assert abs(M.compression_ratio_chars("x" * 20, "y" * 10) - 0.5) < 1e-12
    assert M.compression_ratio_chars("", "abc") == 0.0
    # strip учитывается
    assert abs(M.compression_ratio_chars("  abcdef  ", " abc ") - 0.5) < 1e-12


def test_compute_metrics_assembles_rawmetrics(monkeypatch=None):
    # Подменяем тяжёлую семантику, чтобы не тянуть torch.
    orig = M.bertscore_f1
    M.bertscore_f1 = lambda a, b: 0.777
    try:
        m = M.compute_metrics("нейронные сети обучаются", "нейронные сети")
    finally:
        M.bertscore_f1 = orig
    assert isinstance(m, RawMetrics)
    assert abs(m.sem - 0.777) < 1e-12
    assert abs(m.lex - 1.0) < 1e-12           # «нейронные сети» ⊂ оригинала
    assert 0.0 < m.comp < 1.0                  # реферат короче оригинала


def test_scorer_reuses_model_and_resolved_layers():
    scorer = Mock()
    factory = Mock(return_value=scorer)
    with patch.dict(sys.modules, {"bert_score": SimpleNamespace(BERTScorer=factory)}), \
         patch.object(M, "_SCORER_CACHE", {}), \
         patch.object(M, "_resolve_num_layers", return_value=24) as resolve, \
         patch.object(M, "_cap_tokenizer"):
        assert M._get_scorer("encoder", None, "cpu") is scorer
        assert M._get_scorer("encoder", None, "cpu") is scorer
    resolve.assert_called_once_with("encoder")
    factory.assert_called_once_with(device="cpu", model_type="encoder", num_layers=24)


def test_compression_words_and_dispatch():
    orig = "один два три четыре пять шесть семь восемь девять десять"   # 10 слов
    summ = "один два три четыре пять"                                    # 5 слов
    assert abs(M.compression_ratio_words(orig, summ) - 0.5) < 1e-9
    assert abs(M.compression_ratio(orig, summ, "words") - 0.5) < 1e-9
    assert M.compression_ratio(orig, summ, "chars") == M.compression_ratio_chars(orig, summ)
    assert M.word_count(orig) == 10
    try:
        M.compression_ratio(orig, summ, "tokens")
    except ValueError:
        pass
    else:
        raise AssertionError("ожидался ValueError на неизвестной единице сжатия")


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
