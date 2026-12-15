"""base.py — общая основа синхронных HTTP-клиентов KWE/KGS/TSM.

Клиенты тонкие: собрать запрос по контракту соседа, проверить статус, вернуть
JSON. Никакой оркестрации и повторов — при недоступности сервиса поднимается
``UpstreamError``, а решение (индикатор, 502, пропуск документа) принимает
вызывающий слой.
"""

from __future__ import annotations

from typing import Any, Optional

import httpx


class UpstreamError(RuntimeError):
    """Сервис недоступен или ответил ошибкой (сеть / не-2xx / кривой JSON)."""

    def __init__(self, service: str, detail: str):
        super().__init__(f"{service}: {detail}")
        self.service = service
        self.detail = detail
        self.result = {}


class BaseHttpClient:
    """Синхронный httpx-клиент c базовым URL и единым разбором ошибок.

    ``transport`` — для тестов (httpx.MockTransport), в бою не передаётся.
    """

    service = "upstream"

    def __init__(
        self,
        base_url: str,
        timeout_s: float,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
            transport=transport,
        )

    @property
    def base_url(self) -> str:
        return str(self._client.base_url)

    def _request(
        self,
        method: str,
        path: str,
        json_body: Any = None,
        params: Optional[dict] = None,
    ) -> Any:
        if not self.base_url:
            raise UpstreamError(self.service, "адрес сервиса не задан")
        try:
            resp = self._client.request(method, path, json=json_body, params=params)
        except httpx.HTTPError as exc:
            raise UpstreamError(
                self.service, f"недоступен ({self.base_url}): {exc}"
            ) from exc
        if resp.status_code >= 300:
            error = UpstreamError(
                self.service,
                f"{method} {path} → {resp.status_code}: {resp.text[:300]}",
            )
            if self.service == "KGS":
                try:
                    detail = resp.json().get("detail")
                    if isinstance(detail, dict) and "accounting" in detail:
                        error = UpstreamError(self.service, detail.get("message", "Ошибка KGS"))
                        error.result = detail
                except (ValueError, AttributeError):
                    pass
            raise error
        try:
            return resp.json()
        except ValueError as exc:
            raise UpstreamError(self.service, f"не-JSON ответ {path}") from exc

    def _get(self, path: str, params: Optional[dict] = None) -> Any:
        return self._request("GET", path, params=params)

    def _post(self, path: str, json_body: Any = None) -> Any:
        return self._request("POST", path, json_body=json_body)
