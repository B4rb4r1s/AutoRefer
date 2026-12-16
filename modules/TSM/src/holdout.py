"""Freeze publication groups before metric extraction, filtering or fitting."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import numpy as np


def topic(tag):
    return str(tag or "unknown").split("_")[0]


def fingerprint(text):
    if not text:
        return None
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest() if normalized else None


def counts(rows):
    return dict(sorted(Counter(topic(r.get("tag")) for r in rows).items()))


def stratify(rows, size, seed):
    """Proportional largest remainders, sorted strata, one representative per text."""
    strata = defaultdict(list)
    for r in rows:
        strata[topic(r.get("tag"))].append(r["publication_id"])
    n = len(rows)
    if not 0 < size < n:
        raise ValueError("Размер теста должен быть меньше числа уникальных документов")
    quotas = {s: size * len(ids) // n for s, ids in strata.items()}
    ranked = sorted(strata, key=lambda s: (-(size * len(strata[s]) % n), s))
    for s in ranked[:size - sum(quotas.values())]:
        quotas[s] += 1
    rng = np.random.default_rng(seed)
    return sorted(int(i) for s in sorted(strata)
                  for i in rng.choice(strata[s], quotas[s], replace=False))


def split(pairs, *, test_ids=None, test_size=None, seed=0):
    if (test_ids is None) == (test_size is None):
        raise ValueError("Задайте либо test_ids, либо test_size")
    rows = sorted(pairs, key=lambda r: (r["publication_id"], r.get("abstract_id", 0)))
    by_id, hashes, groups = {}, {}, defaultdict(list)
    for r in rows:
        i = r["publication_id"]
        h = fingerprint(r.get("original_text"))
        if i in hashes and hashes[i] != h:
            raise ValueError(f"Разные тексты для ID {i}")
        if i not in by_id:
            by_id[i], hashes[i] = r, h
            groups[h or i].append(i)
    if test_size is not None:
        test_ids = stratify([by_id[g[0]] for g in groups.values()], test_size, seed)
    if not test_ids or len(test_ids) != len(set(test_ids)) or set(test_ids) - by_id.keys():
        raise ValueError("Пустые, повторные или неизвестные ID теста")
    test = set(test_ids)
    excluded = set()
    for group in groups.values():
        hits = test.intersection(group)
        if len(hits) > 1:
            raise ValueError(f"Дубли текста в тесте {sorted(hits)}")
        if hits:
            excluded.update(group)
    train = [r for r in rows if r["publication_id"] not in excluded]
    if not train:
        raise ValueError("Нет независимых калибровочных пар")
    report = dict(test_ids=list(test_ids), split_seed=seed, stratified=test_size is not None,
                  test_topics=counts([by_id[i] for i in test_ids]), source_topics=counts(rows),
                  source_ids=[r["publication_id"] for r in rows],
                  train_ids=[r["publication_id"] for r in train], train_topics=counts(train),
                  train_abstract_ids=[r.get("abstract_id") for r in train],
                  excluded_duplicates=sorted(excluded-test),
                  duplicate_groups=[g for g in groups.values() if len(g) > 1],
                  text_sha256={str(i): h for i, h in hashes.items()},
                  overlap_before=sorted(test.intersection(by_id)),
                  overlap_train=sorted(test.intersection(r["publication_id"] for r in train)))
    return train, report


def freeze(directory, plan):
    """Content-addressed plan survives a failed calibration, including its order."""
    directory = Path(directory) / "splits"
    directory.mkdir(exist_ok=True, parents=True)
    data = json.dumps(plan, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    name = sha256(data).hexdigest()
    path = directory / (name + ".json")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Повреждён манифест разбиения")
    else:
        with path.open("xb") as f:
            f.write(data)
    return name
