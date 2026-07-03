"""clients — тонкие синхронные HTTP-клиенты сервисов (бриф §2).

По клиенту на сервис: kwe, kgs, tsm. Каждый модуль даёт Http-клиент,
Dummy-заглушку (проверка UX/тестов без поднятых сервисов) и фабрику
``build_*_client(settings)``. Portal — потребитель контрактов, не владелец:
запросы собираются строго по README/swagger соседей, ничего не додумываем.
"""

from .base import UpstreamError
from .kwe import DummyKWEClient, HttpKWEClient, Term, build_kwe_client
from .kgs import DummyKGSClient, HttpKGSClient, build_kgs_client
from .tsm import DummyTSMClient, HttpTSMClient, build_tsm_client

__all__ = [
    "UpstreamError",
    "Term",
    "HttpKWEClient", "DummyKWEClient", "build_kwe_client",
    "HttpKGSClient", "DummyKGSClient", "build_kgs_client",
    "HttpTSMClient", "DummyTSMClient", "build_tsm_client",
]
