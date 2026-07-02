"""
Базовые методы извлечения (бриф §4) — линии сравнения для Главы 4.

Перенесены из modules/KWE-evaluation/baselines/ и адаптированы под единый
интерфейс BaseExtractor: ленивая загрузка зависимостей (конструктор не
падает), параметры per-request, нормализованная форма через pymorphy3.

Методы: tfidf, rake, yake, textrank, spacy, keybert, rutermextract.
"""
import re
from typing import Dict, List, Optional, Tuple

from .base import (
    DEFAULT_TOP_K,
    RU_STOPWORDS,
    BaseExtractor,
    ExtractedTerm,
    lemmatize_phrase,
)
from ..utils.logging import get_logger

logger = get_logger(__name__)


def _top_k(top_k: Optional[int]) -> int:
    return top_k if top_k and top_k > 0 else DEFAULT_TOP_K


def _term(phrase: str, score: float, **meta) -> ExtractedTerm:
    return ExtractedTerm(term=phrase, normalized=lemmatize_phrase(phrase),
                         score=float(score), meta=meta)


class TfidfExtractor(BaseExtractor):
    name = "tfidf"
    title = "TF-IDF"
    description = ("TF-IDF по n-граммам; предложения документа используются "
                   "как псевдокорпус для IDF (scikit-learn).")
    params_doc = [
        {"name": "max_ngram", "type": "int", "default": 3,
         "description": "Максимальная длина n-граммы (1–5)"},
    ]

    def availability(self) -> Tuple[bool, Optional[str]]:
        try:
            import sklearn  # noqa: F401
            return True, None
        except ImportError:
            return False, "пакет scikit-learn не установлен"

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        self.ensure_available()
        from sklearn.feature_extraction.text import TfidfVectorizer

        k = _top_k(top_k)
        max_ngram = int((params or {}).get("max_ngram", 3))

        if not text.strip():
            return []

        sentences = [s.strip() for s in re.split(r'[.!?]+', text)
                     if len(s.strip()) > 20]
        if len(sentences) < 2:
            # Слишком мало предложений — частотный фолбэк
            tokens = [t for t in re.findall(r'[а-яёa-z]+', text.lower())
                      if t not in RU_STOPWORDS and len(t) > 2]
            freq: Dict[str, int] = {}
            for t in tokens:
                freq[t] = freq.get(t, 0) + 1
            top = sorted(freq.items(), key=lambda x: -x[1])[:k]
            if not top:
                return []
            max_f = top[0][1]
            return [_term(t, f / max_f, tf=f) for t, f in top]

        vectorizer = TfidfVectorizer(
            ngram_range=(1, max(1, min(max_ngram, 5))),
            max_features=1000,
            token_pattern=r'[а-яёa-z]{2,}',
            stop_words=list(RU_STOPWORDS),
            lowercase=True,
        )
        try:
            matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            return []

        names = vectorizer.get_feature_names_out()
        avg = matrix.mean(axis=0).A1
        order = avg.argsort()[::-1]
        max_score = avg[order[0]] if len(order) else 1.0

        results = []
        for idx in order:
            if len(results) >= k:
                break
            kw = names[idx]
            if len(kw) > 2 and not kw.isdigit() and max_score > 0:
                results.append(_term(kw, avg[idx] / max_score, tfidf=float(avg[idx])))
        return results


class RakeExtractor(BaseExtractor):
    name = "rake"
    title = "RAKE"
    description = ("Rapid Automatic Keyword Extraction (rake-nltk) с русскими "
                   "стоп-словами; сентенизация — razdel (без данных NLTK).")
    params_doc = [
        {"name": "min_length", "type": "int", "default": 1,
         "description": "Минимальная длина фразы в словах"},
        {"name": "max_length", "type": "int", "default": 4,
         "description": "Максимальная длина фразы в словах"},
    ]

    def availability(self) -> Tuple[bool, Optional[str]]:
        try:
            import rake_nltk  # noqa: F401
            import razdel  # noqa: F401
            return True, None
        except ImportError as e:
            return False, f"пакет не установлен: {e.name}"

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        self.ensure_available()
        import razdel
        from rake_nltk import Rake

        if not text.strip():
            return []

        p = params or {}
        rake = Rake(
            stopwords=sorted(RU_STOPWORDS),
            min_length=int(p.get("min_length", 1)),
            max_length=int(p.get("max_length", 4)),
        )
        # Сентенизация razdel вместо nltk.sent_tokenize (не требует punkt)
        sentences = [s.text for s in razdel.sentenize(text)]
        rake.extract_keywords_from_sentences(sentences)
        ranked = rake.get_ranked_phrases_with_scores()
        if not ranked:
            return []

        k = _top_k(top_k)
        max_score = ranked[0][0] or 1.0
        results = []
        for score, phrase in ranked:
            if len(results) >= k:
                break
            if len(phrase) > 2 and not phrase.replace(' ', '').isdigit():
                results.append(_term(phrase, score / max_score, rake=float(score)))
        return results


class YakeExtractor(BaseExtractor):
    name = "yake"
    title = "YAKE"
    description = ("Yet Another Keyword Extractor — статистический "
                   "безкорпусный метод (у YAKE меньше — важнее; оценки "
                   "инвертированы и нормированы в [0, 1]).")
    params_doc = [
        {"name": "max_ngram_size", "type": "int", "default": 3,
         "description": "Максимальный размер n-граммы"},
        {"name": "deduplication_threshold", "type": "float", "default": 0.9,
         "description": "Порог дедупликации YAKE"},
        {"name": "window_size", "type": "int", "default": 2,
         "description": "Окно контекста"},
    ]

    def availability(self) -> Tuple[bool, Optional[str]]:
        try:
            import yake  # noqa: F401
            return True, None
        except ImportError:
            return False, "пакет yake не установлен"

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        self.ensure_available()
        import yake

        if not text.strip():
            return []

        p = params or {}
        extractor = yake.KeywordExtractor(
            lan="ru",
            n=int(p.get("max_ngram_size", 3)),
            dedupLim=float(p.get("deduplication_threshold", 0.9)),
            windowsSize=int(p.get("window_size", 2)),
            top=100,
        )
        try:
            keywords = extractor.extract_keywords(text)
        except Exception as e:
            logger.warning(f"YAKE extraction failed: {e}")
            return []

        k = _top_k(top_k)
        selected = [(kw, s) for kw, s in keywords if len(kw) > 2][:k]
        if not selected:
            return []

        # У YAKE ниже — важнее: инверсия и нормировка внутри выборки
        min_s = min(s for _, s in selected)
        max_s = max(s for _, s in selected)
        span = max_s - min_s
        results = []
        for kw, s in selected:
            norm = 1.0 - (s - min_s) / span if span > 0 else 1.0
            results.append(_term(kw, max(norm, 0.01), yake=float(s)))
        return results


class TextRankExtractor(BaseExtractor):
    name = "textrank"
    title = "TextRank (standalone)"
    description = ("Графовый PageRank по окну совстречаемости слов — "
                   "самостоятельный экстрактор (не признак ранжирования "
                   "основного метода).")
    params_doc = [
        {"name": "window_size", "type": "int", "default": 5,
         "description": "Окно совстречаемости"},
    ]

    def availability(self) -> Tuple[bool, Optional[str]]:
        return True, None  # numpy — обязательная зависимость сервиса

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        import numpy as np

        if not text.strip():
            return []

        k = _top_k(top_k)
        window = int((params or {}).get("window_size", 5))

        tokens = re.findall(r'[а-яёa-z]+', text.lower())
        filtered = [t for t in tokens if t not in RU_STOPWORDS and len(t) > 2]

        if len(filtered) < 3:
            freq: Dict[str, int] = {}
            for t in filtered:
                freq[t] = freq.get(t, 0) + 1
            top = sorted(freq.items(), key=lambda x: -x[1])[:k]
            if not top:
                return []
            max_f = top[0][1]
            return [_term(t, f / max_f, tf=f) for t, f in top]

        vocab = list(set(filtered))
        word2idx = {w: i for i, w in enumerate(vocab)}
        n = len(vocab)

        cooccur = np.zeros((n, n))
        for i, token in enumerate(filtered):
            lo, hi = max(0, i - window), min(len(filtered), i + window + 1)
            for j in range(lo, hi):
                if i != j:
                    cooccur[word2idx[token], word2idx[filtered[j]]] += 1

        row_sums = cooccur.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        transition = cooccur / row_sums

        damping = 0.85
        scores = np.ones(n) / n
        for _ in range(50):
            new_scores = (1 - damping) / n + damping * transition.T @ scores
            if np.abs(new_scores - scores).sum() < 1e-6:
                break
            scores = new_scores

        order = scores.argsort()[::-1][:k]
        max_score = scores[order[0]] if len(order) and scores[order[0]] > 0 else 1.0
        return [_term(vocab[i], scores[i] / max_score, pagerank=float(scores[i]))
                for i in order]


class SpacyExtractor(BaseExtractor):
    name = "spacy"
    title = "SpaCy (именные группы)"
    description = ("Именные группы, именованные сущности и частотные "
                   "содержательные слова из spaCy-модели русского языка.")
    params_doc = [
        {"name": "model_name", "type": "str", "default": "ru_core_news_sm",
         "description": "spaCy-модель (ru_core_news_sm / ru_core_news_md)"},
    ]

    _KEYWORD_POS = {"NOUN", "PROPN", "ADJ"}

    def __init__(self):
        self._nlp_cache: Dict[str, object] = {}

    def availability(self) -> Tuple[bool, Optional[str]]:
        try:
            import spacy  # noqa: F401
        except ImportError:
            return False, "пакет spacy не установлен"
        try:
            self._load("ru_core_news_sm")
            return True, None
        except Exception:
            return False, ("spaCy-модель ru_core_news_sm не установлена "
                           "(python -m spacy download ru_core_news_sm)")

    def _load(self, model_name: str):
        if model_name not in self._nlp_cache:
            import spacy
            self._nlp_cache[model_name] = spacy.load(model_name)
        return self._nlp_cache[model_name]

    @staticmethod
    def _valid(candidate: str) -> bool:
        candidate = candidate.strip()
        return (len(candidate) > 2
                and candidate.lower() not in RU_STOPWORDS
                and not candidate.replace(' ', '').isdigit())

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        self.ensure_available()
        from collections import Counter

        if not text.strip():
            return []

        model_name = (params or {}).get("model_name", "ru_core_news_sm")
        try:
            nlp = self._load(model_name)
        except Exception as e:
            raise ValueError(f"spaCy-модель '{model_name}' недоступна: {e}") from e

        doc = nlp(text)
        candidates: Counter = Counter()

        for ent in doc.ents:  # сущности — вес 3
            if self._valid(ent.text):
                candidates[ent.text.strip()] += 3
        try:
            for chunk in doc.noun_chunks:  # именные группы — вес 2
                chunk_text = chunk.text.strip() if len(chunk) <= 3 else chunk.root.text.strip()
                if self._valid(chunk_text):
                    candidates[chunk_text] += 2
        except NotImplementedError:
            pass
        for token in doc:  # содержательные слова — вес 1
            if token.pos_ in self._KEYWORD_POS and self._valid(token.text):
                candidates[token.text.strip()] += 1

        if not candidates:
            return []

        top = candidates.most_common(_top_k(top_k))
        max_score = top[0][1]
        return [_term(kw, score / max_score, votes=score) for kw, score in top]


class KeyBERTExtractor(BaseExtractor):
    name = "keybert"
    title = "KeyBERT"
    description = ("Косинусная близость эмбеддингов документа и кандидатных "
                   "n-грамм (sentence-transformers); тяжёлая модель — "
                   "рекомендуется docker/GPU.")
    params_doc = [
        {"name": "model_name", "type": "str",
         "default": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
         "description": "Модель sentence-transformers "
                        "(для русского также ai-forever/sbert_large_nlu_ru)"},
        {"name": "max_ngram", "type": "int", "default": 3,
         "description": "Максимальная длина кандидатной n-граммы"},
        {"name": "use_mmr", "type": "bool", "default": True,
         "description": "Maximal Marginal Relevance для разнообразия"},
        {"name": "diversity", "type": "float", "default": 0.5,
         "description": "Параметр разнообразия MMR (0–1)"},
    ]

    _DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self):
        self._model_cache: Dict[str, object] = {}

    def availability(self) -> Tuple[bool, Optional[str]]:
        try:
            import keybert  # noqa: F401
            return True, None
        except ImportError:
            return False, "пакет keybert не установлен (pip install keybert)"

    def _load(self, model_name: str):
        if model_name not in self._model_cache:
            from keybert import KeyBERT
            self._model_cache[model_name] = KeyBERT(model=model_name)
        return self._model_cache[model_name]

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        self.ensure_available()

        if not text.strip():
            return []

        p = params or {}
        model_name = p.get("model_name", self._DEFAULT_MODEL)
        try:
            kw_model = self._load(model_name)
        except Exception as e:
            raise ValueError(f"Модель KeyBERT '{model_name}' недоступна: {e}") from e

        k = _top_k(top_k)
        try:
            keywords = kw_model.extract_keywords(
                text,
                keyphrase_ngram_range=(1, int(p.get("max_ngram", 3))),
                stop_words=sorted(RU_STOPWORDS),
                use_mmr=bool(p.get("use_mmr", True)),
                diversity=float(p.get("diversity", 0.5)),
                top_n=k * 3,  # запас под фильтрацию
            )
        except Exception as e:
            logger.warning(f"KeyBERT extraction failed: {e}")
            return []

        results = []
        for kw, score in keywords:
            if len(results) >= k:
                break
            words = kw.lower().split()
            if len(kw) > 2 and not all(w in RU_STOPWORDS for w in words):
                results.append(_term(kw, max(0.0, min(1.0, float(score))),
                                     cosine=float(score)))
        return results


class RuTermExtractExtractor(BaseExtractor):
    name = "rutermextract"
    title = "ruTermExtract"
    description = ("Морфолого-статистическое извлечение терминов для "
                   "русского языка (библиотека rutermextract); термины "
                   "возвращаются уже нормализованными.")
    params_doc = []

    def availability(self) -> Tuple[bool, Optional[str]]:
        try:
            import rutermextract  # noqa: F401
            return True, None
        except ImportError:
            return False, "пакет rutermextract не установлен"

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        self.ensure_available()
        from rutermextract import TermExtractor

        if not text.strip():
            return []

        try:
            terms = TermExtractor()(text)
        except Exception as e:
            logger.warning(f"ruTermExtract failed: {e}")
            return []
        if not terms:
            return []

        k = _top_k(top_k)
        max_count = max((t.count for t in terms), default=1)
        results = []
        for term in terms:
            if len(results) >= k:
                break
            if len(term.normalized) > 2:
                results.append(ExtractedTerm(
                    term=term.normalized,      # библиотека нормализует сама
                    normalized=term.normalized.lower(),
                    score=float(term.count / max_count),
                    meta={"count": term.count},
                ))
        return results
