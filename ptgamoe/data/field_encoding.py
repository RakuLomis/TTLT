"""Field modality helpers, SII exclusion predicates, and categorical/address normalization."""
from __future__ import annotations

from typing import Any, List

import pandas as pd

OOV_TOKEN = "__OOV__"
PORTS = ("tcp.srcport", "tcp.dstport")

STRICT_EXCLUDED_EXACT = frozenset({
    "eth.src", "eth.dst",
    "ip.src", "ip.dst", "ip.checksum",
    "tcp.srcport", "tcp.dstport", "tcp.checksum",
    "tls.handshake.random_time",
    "tls.handshake.session_id",
    "tls.handshake.session_id_length",
    "tls.handshake.session_ticket",
    "tls.handshake.session_ticket_length",
    "tls.handshake.extensions_server_name",
    "tls.handshake.extensions_server_name_len",
    "tls.handshake.extensions_server_name_list_len",
    "tls.handshake.extensions_server_name_type",
})

METADATA_EXACT = frozenset({
    "label", "label_id", "stream_id", "flow_id", "packet_id",
    "source_packet_id", "packet_rank", "original_frame_number",
    "tcp.stream", "frame.number", "frame.time_epoch",
})


def is_metadata_field(field_name: str) -> bool:
    return field_name in METADATA_EXACT or field_name.startswith(("frame.", "identity."))


def is_strict_excluded(field_name: str) -> bool:
    if field_name in STRICT_EXCLUDED_EXACT:
        return True
    if field_name.startswith(("eth.", "tls.x509", "tls.handshake.extensions_server_name")):
        return True
    return False


def normalize_categorical_value(value: Any) -> str:
    """Return canonical lowercase hex/string category, or `__OOV__` when absent."""
    if value is None or bool(pd.isna(value)):
        return OOV_TOKEN
    text = str(value).strip()
    if not text or text.upper() == OOV_TOKEN:
        return OOV_TOKEN
    text = text.lower()
    if text.startswith("0x"):
        text = text[2:]
    return text if text else OOV_TOKEN


def preprocess_address(addr_str: Any, addr_type: str) -> List[int]:
    """Convert hexadecimal IPv4 (4 octets) or MAC (6 octets) string into byte integers."""
    num_octets = 4 if addr_type == "address_ipv4" else 6
    expected_len = num_octets * 2
    if addr_str is None or bool(pd.isna(addr_str)):
        return [0] * num_octets
    s = str(addr_str).strip().lower()
    if "x" in s:
        s = s.split("x")[-1]
    s = "".join(ch for ch in s if ch in "0123456789abcdef")
    if not s:
        return [0] * num_octets
    s = s.zfill(expected_len)[:expected_len]
    return [int(s[i : i + 2], 16) for i in range(0, expected_len, 2)]
