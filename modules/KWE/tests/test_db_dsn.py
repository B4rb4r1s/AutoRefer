"""Тест фикса DSN-ловушки в data/db.py (решение Gate Ф0).

Раньше Database.conn ВСЕГДА сначала пробовал живую удалённую БД, даже при
явно переданном DSN — запись могла незаметно уйти в исследовательскую БД.
Теперь: явный DSN уважается строго; remote->local fallback только у
Database() без аргументов. Сеть не используется (psycopg.connect подменён).
"""
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import src.db as kwe_db  # noqa: E402  (регистрирует data/ в sys.path)
import db as data_db  # noqa: E402  (сам модуль data/db.py)


class _FakeConn:
    closed = False


def test_explicit_dsn_only(monkeypatch):
    attempts = []

    def fake_connect(dsn, **kwargs):
        attempts.append(dsn)
        return _FakeConn()

    monkeypatch.setattr(data_db.psycopg, "connect", fake_connect)
    db = data_db.Database("postgresql://u:p@example:5432/testdb")
    _ = db.conn
    assert attempts == ["postgresql://u:p@example:5432/testdb"], \
        "явный DSN должен использоваться строго, без remote-first"


def test_default_remote_then_local_fallback(monkeypatch):
    attempts = []

    def fake_connect(dsn, **kwargs):
        attempts.append(dsn)
        if dsn == data_db.REMOTE_DSN:
            raise OSError("remote недоступен")
        return _FakeConn()

    monkeypatch.setattr(data_db.psycopg, "connect", fake_connect)
    db = data_db.Database()
    _ = db.conn
    assert attempts == [data_db.REMOTE_DSN, data_db.DEFAULT_DSN]


def test_kwe_db_reexport():
    assert kwe_db.Database is data_db.Database
