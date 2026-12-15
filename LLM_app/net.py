# LLM_app/net.py

"""
Сетевые настройки исходящих HTTP-запросов к внешним API.

Зачем: на машинах с включённым VPN бывает «чёрная дыра» IPv6 — DNS отдаёт
AAAA-адрес первым, Windows пытается подключиться по нему и ждёт ~21 с
таймаута SYN, и только потом переключается на IPv4. Каждый LLM-вызов
становится на 21 с дольше. Привязка исходящего сокета к 0.0.0.0
(IPv4 any) заставляет httpx сразу идти по IPv4.

Отключается переменной LLM_API_FORCE_IPV4=0 (нужно, если хост IPv6-only).
"""

from __future__ import annotations

import os


def ipv4_only_enabled() -> bool:
    raw = str(os.getenv("LLM_API_FORCE_IPV4", "1")).strip().lower()
    return raw not in ("0", "false", "no", "off", "")


def httpx_transport_kwargs() -> dict:
    """kwargs для httpx.HTTPTransport / AsyncHTTPTransport.

    Пустой словарь — поведение по умолчанию (IPv4/IPv6 как решит ОС).
    """
    if not ipv4_only_enabled():
        return {}
    return {"local_address": "0.0.0.0"}
