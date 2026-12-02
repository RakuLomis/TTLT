"""Streaming TShark PDML dissection and physical SII byte/field sanitization.

Self-contained implementation of PTGAMoEv2's pre-graph sanitization operator Pi_strict(.):
- Strips link-layer headers (Ethernet / VLAN / raw IP linktypes) without leaking MACs.
- Reassembles only the causal prefix per TCP direction to verify byte provenance of clear
  TLS Hello records and physically excises IP/port/checksums, SNI (type 0), SessionTicket
  (type 35), PreSharedKey (type 41), legacy SessionID, and non-public ALPN strings.
- Runs endpoint-disjoint batched TShark PDML with streaming XML parsing (`ET.iterparse`)
  to emit structured `{split}.fields.csv.gz` and `{split}.index.csv.gz` tables under
  `drop` (strict w/o SII) and/or `retained` (diagnostic w/ SII).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, Iterable, List, Tuple
import xml.etree.ElementTree as ET

import dpkt
import yaml


STRUCTURE_KEYS = (
    "ip_version", "ip_header_length", "ip_tos", "ip_total_length", "ip_flags", "ip_ttl",
    "tcp_flags", "tcp_window", "tcp_seq", "tcp_ack", "tcp_urgent",
)


def extract_ip_packet(raw: bytes, linktype: int) -> Tuple[bytes, int, int, tuple, list]:
    """Locate the IPv4/TCP packet inside a raw capture frame and identify header SII spans."""
    if linktype == 1:
        if len(raw) < 14:
            raise ValueError("Truncated Ethernet header")
        offset, protocol = 14, int.from_bytes(raw[12:14], "big")
        while protocol in (0x8100, 0x88A8, 0x9100):
            if len(raw) < offset + 4:
                raise ValueError("Truncated VLAN header")
            protocol = int.from_bytes(raw[offset + 2 : offset + 4], "big")
            offset += 4
        if protocol != 0x0800:
            raise ValueError("Selected frame is not IPv4")
    elif linktype in (12, 101, 228):
        offset = 0
    elif linktype in (0, 108):
        offset = 4
    elif linktype == 113:
        offset = 16
    elif linktype == 276:
        offset = 20
    else:
        raise ValueError(f"Unsupported capture linktype: {linktype}")

    data = raw[offset:]
    if len(data) < 20 or (data[0] >> 4) != 4:
        raise ValueError("Selected packet is not a valid IPv4 datagram")
    total = int.from_bytes(data[2:4], "big")
    ihl = (data[0] & 0x0F) * 4
    if ihl < 20 or len(data) < ihl or total < ihl:
        raise ValueError("Invalid IPv4 header/total length")
    if int.from_bytes(data[6:8], "big") & 0x1FFF:
        raise ValueError("Fragmented IPv4 packet is unsupported")
    data = data[:total]
    if data[9] != 6 or len(data) < ihl + 20:
        raise ValueError("Selected packet lacks complete TCP header")
    tcp_hl = (data[ihl + 12] >> 4) * 4
    if tcp_hl < 20 or len(data) < ihl + tcp_hl:
        raise ValueError("Truncated TCP options")

    endpoints = (
        bytes(data[12:16]),
        bytes(data[ihl : ihl + 2]),
        bytes(data[16:20]),
        bytes(data[ihl + 2 : ihl + 4]),
    )
    masks = [
        (10, 12, "ip.checksum"),
        (12, 20, "ip.src/dst"),
        (ihl, ihl + 4, "tcp.srcport/dstport"),
        (ihl + 16, ihl + 18, "tcp.checksum"),
    ]
    seq = int.from_bytes(data[ihl + 4 : ihl + 8], "big")
    return bytes(data), ihl + tcp_hl, seq, endpoints, masks


def _tls_sni_ranges(stream: bytearray) -> Tuple[List[Tuple[int, int, str]], Counter]:
    handshake, positions, cursor = bytearray(), [], 0
    ranges: List[Tuple[int, int, str]] = []
    diagnostics: Counter = Counter()
    while cursor < len(stream):
        if cursor + 5 > len(stream):
            ranges.append((cursor, len(stream), "unrecognized_payload_fail_closed"))
            diagnostics["unrecognized_payload"] += 1
            break
        kind, major, minor = stream[cursor : cursor + 3]
        if kind not in (20, 21, 22, 23, 24) or major != 3 or minor > 4:
            ranges.append((cursor, len(stream), "unrecognized_payload_fail_closed"))
            diagnostics["unrecognized_payload"] += 1
            break
        length = int.from_bytes(stream[cursor + 3 : cursor + 5], "big")
        end = min(cursor + 5 + length, len(stream))
        if kind == 22:
            handshake.extend(stream[cursor + 5 : end])
            positions.extend(range(cursor + 5, end))
        cursor += 5 + length

    cursor = 0
    while cursor < len(handshake):
        if len(handshake) - cursor < 4:
            if handshake[cursor] == 1:
                ranges += [(p, p + 1, "incomplete_clienthello_fail_closed") for p in positions[cursor:]]
                diagnostics["incomplete_clienthello"] += 1
            break
        kind = handshake[cursor]
        end = cursor + 4 + int.from_bytes(handshake[cursor + 1 : cursor + 4], "big")
        if kind == 1:
            if end > len(handshake):
                ranges += [(p, p + 1, "incomplete_clienthello_fail_closed") for p in positions[cursor:]]
                diagnostics["incomplete_clienthello"] += 1
                break
            body = handshake[cursor + 4 : end]
            try:
                if len(body) < 35:
                    raise ValueError("Missing ClientHello header")
                p = 35 + body[34]
                if p + 2 > len(body):
                    raise ValueError("Truncated SessionID")
                ciphers = int.from_bytes(body[p : p + 2], "big")
                if ciphers < 2 or ciphers % 2 or p + 2 + ciphers + 1 > len(body):
                    raise ValueError("Invalid cipher suites")
                p += 2 + ciphers
                comp = body[p]
                if comp < 1 or p + 1 + comp > len(body):
                    raise ValueError("Invalid compression methods")
                p += 1 + comp
                if p < len(body):
                    if p + 2 > len(body):
                        raise ValueError("Truncated extensions header")
                    ext_end = p + 2 + int.from_bytes(body[p : p + 2], "big")
                    p += 2
                    if ext_end != len(body):
                        raise ValueError("Invalid extensions length")
                    while p < ext_end:
                        if p + 4 > ext_end:
                            raise ValueError("Invalid extension header")
                        ext_type = int.from_bytes(body[p : p + 2], "big")
                        next_p = p + 4 + int.from_bytes(body[p + 2 : p + 4], "big")
                        if next_p > ext_end:
                            raise ValueError("Invalid extension body")
                        if ext_type == 0:
                            idxs = positions[cursor + 4 + p : cursor + 4 + next_p]
                            ranges += [(i, i + 1, "tls.server_name_extension_family") for i in idxs]
                            diagnostics["sni_extensions"] += 1
                        p = next_p
            except (IndexError, ValueError):
                ranges += [(p, p + 1, "malformed_clienthello_fail_closed") for p in positions[cursor:end]]
                diagnostics["malformed_clienthello"] += 1
        cursor = end
    return ranges, diagnostics


def sanitize_connection_prefix(packets: List[Tuple[Dict[str, Any], bytes, int]]) -> Tuple[List[Dict[str, Any]], Counter]:
    """Identify header and TLS SNI byte ranges on a causal flow prefix."""
    records, payloads, first_ep = [], defaultdict(list), None
    for row, raw, linktype in packets:
        data, payload_offset, seq, endpoints, masks = extract_ip_packet(raw, linktype)
        if first_ep is None:
            first_ep = endpoints
        rev = (first_ep[2], first_ep[3], first_ep[0], first_ep[1])
        if endpoints not in (first_ep, rev):
            raise ValueError("Connection contains mismatched TCP endpoint pairs")
        direction = 1 if endpoints == first_ep else -1
        mutable = bytearray(data)
        for s, e, _ in masks:
            mutable[s:e] = bytes(e - s)
        rec = {
            "packet_id": row["source_packet_id"],
            "original_frame_number": int(row["original_frame_number"]),
            "frame_number": int(row["original_frame_number"]),
            "packet_rank": int(row["packet_rank"]),
            "timestamp_ns": int(Decimal(str(row["frame.time_epoch"])) * 1_000_000_000),
            "direction": direction,
            "original_len": len(data),
            "source_ip_sha256": hashlib.sha256(data).hexdigest(),
            "mask_ranges": [{"start": a, "end": b, "reason": r} for a, b, r in masks],
            "_bytes": mutable,
        }
        records.append(rec)
        if len(data) > payload_offset:
            payloads[direction].append((seq, data[payload_offset:], len(records) - 1, payload_offset))

    stats: Counter = Counter()
    for segments in payloads.values():
        anchor = segments[0][0]
        mapped = [
            (((seq - anchor + (1 << 31)) % (1 << 32)) - (1 << 31), data, idx, off)
            for seq, data, idx, off in segments
        ]
        base = min(s[0] for s in mapped)
        end = max(seq + len(data) for seq, data, _, _ in mapped)
        if end - base > 4 * 1024 * 1024:
            for _, data, idx, off in mapped:
                stop = off + len(data)
                records[idx]["_bytes"][off:stop] = bytes(len(data))
                records[idx]["mask_ranges"].append({"start": off, "end": stop, "reason": "sparse_sequence_payload_fail_closed"})
            stats["sparse_sequence_payload"] += 1
            continue
        stream, present = bytearray(end - base), bytearray(end - base)
        conflict = False
        for seq, data, _, _ in mapped:
            start = seq - base
            for j, val in enumerate(data, start):
                if present[j] and stream[j] != val:
                    conflict = True
                stream[j], present[j] = val, 1
        if conflict or 0 in present:
            ranges = [(0, len(stream), "gapped_or_conflicting_payload_fail_closed")]
            stats["gapped_or_conflicting_payload"] += 1
        else:
            ranges, diag = _tls_sni_ranges(stream)
            stats.update(diag)

        grouped = defaultdict(list)
        for a, b, reason in ranges:
            grouped[reason].append((a, b))
        for reason, pieces in grouped.items():
            merged: List[Tuple[int, int]] = []
            for a, b in sorted(pieces):
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
                else:
                    merged.append((a, b))
            for seq, data, idx, off in mapped:
                left, right = seq - base, seq - base + len(data)
                for a, b in merged:
                    begin, finish = max(left, a), min(right, b)
                    if begin < finish:
                        st, sp = off + begin - left, off + finish - left
                        records[idx]["_bytes"][st:sp] = bytes(sp - st)
                        records[idx]["mask_ranges"].append({"start": st, "end": sp, "reason": reason})

    for rec in records:
        data = bytes(rec.pop("_bytes"))
        rec["ip_bytes_hex"] = data.hex()
        rec["strict_ip_sha256"] = hashlib.sha256(data).hexdigest()
    return records, stats


def merge_ranges(ranges: Iterable[Tuple[int, int, str]], size: int) -> List[Tuple[int, int, set]]:
    checked = []
    for s, e, reason in ranges:
        if not (0 <= s < e <= size):
            raise ValueError("Removal range outside packet bounds")
        checked.append((s, e, reason))
    merged: List[Tuple[int, int, set]] = []
    for s, e, reason in sorted(checked):
        if merged and s <= merged[-1][1]:
            a, b, rs = merged[-1]
            merged[-1] = (a, max(b, e), rs | {reason})
        else:
            merged.append((s, e, {reason}))
    return merged


def _valid_extension(typ: int, value: bytes, kind: int) -> bool:
    n = len(value)
    if typ in (10, 13, 50):
        return n >= 4 and int.from_bytes(value[:2], "big") == n - 2 and (n - 2) % 2 == 0
    if typ == 11:
        return n >= 2 and value[0] == n - 1
    if typ == 21:
        return not any(value)
    if typ in (22, 23):
        return n == 0
    if typ == 27:
        return n >= 3 and value[0] == n - 1 and (n - 1) % 2 == 0
    if typ == 28:
        return n == 2 and 64 <= int.from_bytes(value, "big") <= 16385
    if typ == 43:
        return (n >= 3 and value[0] == n - 1 and (n - 1) % 2 == 0) if kind == 1 else n == 2
    if typ == 45:
        return kind == 1 and n >= 2 and value[0] == n - 1 and all(x in (0, 1) for x in value[1:])
    if typ == 49:
        return kind == 1 and n == 0
    if typ == 51:
        if kind == 2:
            return n == 2 or (n >= 5 and int.from_bytes(value[2:4], "big") == n - 4)
        if n < 2 or int.from_bytes(value[:2], "big") != n - 2:
            return False
        p, seen = 2, set()
        while p < n:
            if p + 4 > n:
                return False
            grp, sz = int.from_bytes(value[p : p + 2], "big"), int.from_bytes(value[p + 2 : p + 4], "big")
            p += 4
            if not sz or p + sz > n or grp in seen:
                return False
            seen.add(grp)
            p += sz
        return p == n
    return False


def _hello_ranges(body: bytes, sni_mask: bytes, policy: Dict[str, Any], kind: int) -> List[Tuple[int, int, str]]:
    if len(body) < 35 or body[:2] not in (b"\x03\x01", b"\x03\x02", b"\x03\x03"):
        raise ValueError("Malformed Hello fixed header")
    sess_len = body[34]
    if sess_len > 32 or 35 + sess_len > len(body):
        raise ValueError("Malformed legacy session ID")
    p = 35 + sess_len
    removals = [(34, p, "tls_legacy_session_id_length_and_value")]
    if kind == 1:
        if p + 2 > len(body):
            raise ValueError("Missing cipher list")
        n = int.from_bytes(body[p : p + 2], "big")
        p += 2
        if n < 2 or n % 2 != 0 or p + n + 1 > len(body):
            raise ValueError("Invalid cipher list")
        p += n
        n = body[p]
        p += 1
        if n < 1 or p + n > len(body):
            raise ValueError("Invalid compression list")
        p += n
    else:
        if p + 3 > len(body):
            raise ValueError("Missing ServerHello cipher/compression")
        p += 3
    if p == len(body):
        return removals
    if p + 2 > len(body):
        raise ValueError("Missing extension list length")
    ext_end = p + 2 + int.from_bytes(body[p : p + 2], "big")
    p += 2
    if ext_end != len(body):
        raise ValueError("Invalid Hello extension list length")
    seen = set()
    allow = set(policy["allowed_tls_extension_types"])
    drop_types = set(policy["drop_tls_extension_types"])
    while p < ext_end:
        if sni_mask[p]:
            q = p + 1
            while q < ext_end and sni_mask[q]:
                q += 1
            removals.append((p, q, "tls_server_name_entire_extension"))
            p = q
            continue
        if p + 4 > ext_end:
            raise ValueError("Truncated extension header")
        typ = int.from_bytes(body[p : p + 2], "big")
        q = p + 4 + int.from_bytes(body[p + 2 : p + 4], "big")
        if q > ext_end or typ in seen:
            raise ValueError("Malformed or repeated extension")
        seen.add(typ)
        if typ in drop_types:
            removals.append((p, q, f"tls_dropped_ext_{typ}"))
        elif typ == 16:
            val = body[p + 4 : q]
            valid = len(val) >= 2 and int.from_bytes(val[:2], "big") == len(val) - 2
            k, names = 2, []
            while valid and k < len(val):
                n = val[k]
                k += 1
                valid = n > 0 and k + n <= len(val)
                if valid:
                    names.append(val[k : k + n])
                    k += n
            if not valid or not names or k != len(val) or any(nm not in (b"h2", b"http/1.1") for nm in names):
                removals.append((p, q, "tls_nonpublic_alpn"))
        elif typ not in allow or not _valid_extension(typ, body[p + 4 : q], kind):
            removals.append((p, q, "tls_unclassified_or_malformed_extension"))
        p = q
    return removals


def compute_strict_byte_audit_records(strict_pkts: List[Dict[str, Any]], policy: Dict[str, Any]) -> List[Dict[str, Any]]:
    records = []
    for pkt in strict_pkts:
        data = bytes.fromhex(pkt["ip_bytes_hex"])
        ihl = (data[0] & 0x0F) * 4
        tcp_hl = (data[ihl + 12] >> 4) * 4
        ranges = [(m["start"], m["end"], "parent_mask:" + m["reason"]) for m in pkt["mask_ranges"]]
        ranges.extend([
            (10, 12, "ip_checksum"),
            (12, 20, "ip_addresses"),
            (ihl, ihl + 4, "tcp_ports"),
            (ihl + 16, ihl + 18, "tcp_checksum"),
        ])
        records.append({
            "source": pkt,
            "data": data,
            "payload_offset": ihl + tcp_hl,
            "seq": int.from_bytes(data[ihl + 4 : ihl + 8], "big"),
            "ranges": ranges,
        })

    diag = Counter()
    for d_val in (-1, 1):
        dir_recs = [r for r in records if r["source"]["direction"] == d_val and r["payload_offset"] < len(r["data"])]
        if not dir_recs:
            continue
        ref = dir_recs[0]["seq"]
        segs = [((((r["seq"] - ref + (1 << 31)) % (1 << 32)) - (1 << 31)), r) for r in dir_recs]
        base = min(p for p, _ in segs)
        size = max(p - base + len(r["data"]) - r["payload_offset"] for p, r in segs)
        if size > 1024 * 1024:
            for r in dir_recs:
                r["ranges"].append((r["payload_offset"], len(r["data"]), "sparse_payload"))
            continue
        stream, seen, pmask, smask = (bytearray(size) for _ in range(4))
        mapping, conflict = [], False
        for p, r in segs:
            st, off = p - base, r["payload_offset"]
            chunk = r["data"][off:]
            mapping.append((st, st + len(chunk), r, off))
            for i, b in enumerate(chunk):
                j = st + i
                if seen[j] and stream[j] != b:
                    conflict = True
                seen[j], stream[j] = 1, b
            for a, b, reason in r["ranges"]:
                a, b = max(a, off), min(b, len(r["data"]))
                if a < b:
                    pmask[st + a - off : st + b - off] = bytes([1]) * (b - a)
                    if reason == "parent_mask:tls.server_name_extension_family":
                        smask[st + a - off : st + b - off] = bytes([1]) * (b - a)
        if conflict or not all(seen):
            for r in dir_recs:
                r["ranges"].append((r["payload_offset"], len(r["data"]), "gapped_payload"))
            continue

        def _drop(a: int, b: int, reason: str) -> None:
            if a >= b:
                return
            for left, right, r_obj, off_i in mapping:
                s_i, e_i = max(a, left), min(b, right)
                if s_i < e_i:
                    r_obj["ranges"].append((off_i + s_i - left, off_i + e_i - left, reason))

        def _drop_pos(pos_list: List[int], reason: str) -> None:
            if not pos_list:
                return
            a_i = prev_i = pos_list[0]
            for cur_i in pos_list[1:]:
                if cur_i != prev_i + 1:
                    _drop(a_i, prev_i + 1, reason)
                    a_i = cur_i
                prev_i = cur_i
            _drop(a_i, prev_i + 1, reason)

        hs, hs_pos, cur, after_ccs = bytearray(), [], 0, False
        while cur < size:
            if cur + 5 > size or any(pmask[cur : cur + 5]):
                _drop(cur, size, "incomplete_tls_record")
                break
            kind, maj, minv = stream[cur : cur + 3]
            ln = int.from_bytes(stream[cur + 3 : cur + 5], "big")
            end = cur + 5 + ln
            if kind not in (20, 21, 22, 23, 24) or maj != 3 or minv > 4 or not ln or ln > 18432 or end > size:
                _drop(cur, size, "invalid_tls_record")
                break
            if kind == 22:
                if after_ccs:
                    _drop(cur, end, "post_ccs_handshake")
                else:
                    hs.extend(stream[cur + 5 : end])
                    hs_pos.extend(range(cur + 5, end))
            elif kind == 20:
                if ln != 1 or stream[cur + 5] != 1:
                    _drop(cur, end, "malformed_ccs")
                after_ccs = True
            elif kind == 21 and ln != 2:
                _drop(cur, end, "alert_record")
            elif kind == 24:
                _drop(cur, end, "heartbeat_record")
            cur = end

        cur = 0
        while cur < len(hs):
            if cur + 4 > len(hs) or any(pmask[p] for p in hs_pos[cur : cur + 4]):
                _drop_pos(hs_pos[cur:], "incomplete_clear_handshake")
                break
            kind = hs[cur]
            end = cur + 4 + int.from_bytes(hs[cur + 1 : cur + 4], "big")
            if end > len(hs):
                _drop_pos(hs_pos[cur:], "incomplete_clear_handshake")
                break
            if kind not in policy["clear_handshake_allowlist"]:
                _drop_pos(hs_pos[cur:end], f"omitted_handshake_{kind}")
            else:
                bpos = hs_pos[cur + 4 : end]
                try:
                    if any(pmask[p] and not smask[p] for p in bpos):
                        raise ValueError("Parent mask intersects Hello")
                    rems = _hello_ranges(bytes(hs[cur + 4 : end]), bytes(smask[p] for p in bpos), policy, kind)
                    for a_i, b_i, rsn in rems:
                        _drop_pos(bpos[a_i:b_i], rsn)
                except ValueError:
                    _drop_pos(hs_pos[cur:end], "malformed_hello")
            cur = end
    _ = diag
    return records


def extract_retained_fields(pkt_xml: ET.Element, fields: List[str]) -> Dict[str, str]:
    wanted = set(fields)
    result = {f: "" for f in fields}
    for node in pkt_xml.iter("field"):
        name = node.get("name")
        if name not in wanted or node.get("hide") == "yes":
            continue
        val = node.get("value")
        if val is None:
            val = node.get("show")
        if val is not None and len(val) < 64:
            result[name] = val
    return result


def project_strict_drop_fields(pkt_xml: ET.Element, raw_ip: bytes, rec: Dict[str, Any], policy: Dict[str, Any]) -> Dict[str, str]:
    fields = set(policy["ptgamoe_candidate_fields"])
    allowed_ext = set(policy["allowed_tls_extension_types"])
    allowed_alpn = {s.encode("ascii").hex() for s in policy["allowed_alpn_bytes"]}
    values: Dict[str, str] = {}
    candidates: List[Tuple[str, str, int, int]] = []
    reassembled = any(
        n.get("name") in ("tcp.reassembled.data", "tls.reassembled.data", "tcp.segment.count", "tls.segment.count")
        for n in pkt_xml.iter("field")
    )
    payload_start = extract_ip_packet(raw_ip, 101)[1]

    def _num(node):
        return int(node.get("value"), 16) if node is not None and node.get("value") else None

    def _visit(node, ok_hs=False, ok_ext=False):
        name = node.get("name", "")
        if name == "tls.handshake":
            k = _num(node.find("field[@name='tls.handshake.type']"))
            if k not in policy["clear_handshake_allowlist"]:
                return
            ok_hs = True
        ext_el = node.find("field[@name='tls.handshake.extension.type']")
        if ext_el is not None:
            k = _num(ext_el)
            if k not in allowed_ext:
                return
            if k == 16:
                names = [
                    x.get("value", "").lower()
                    for x in node.iter("field")
                    if x.get("name") == "tls.handshake.extensions_alpn_str"
                ]
                if not names or not all(n in allowed_alpn for n in names):
                    return
            ok_ext = True
        if name in fields and node.get("hide") != "yes":
            val = node.get("value", node.get("show"))
            if val is not None and len(val) < 64:
                if not name.startswith("tls."):
                    values[name] = val
                else:
                    in_hs = not name.startswith("tls.handshake.") or ok_hs
                    needs_ext = name in (
                        "tls.handshake.extension.type",
                        "tls.handshake.extension.len",
                        "tls.handshake.extensions_alpn_str",
                    )
                    pos, sz = int(node.get("pos", "-1")), int(node.get("size", "0"))
                    if (
                        in_hs
                        and (not needs_ext or ok_ext)
                        and not reassembled
                        and sz > 0
                        and payload_start <= pos
                        and pos + sz <= len(raw_ip)
                        and raw_ip[pos : pos + sz].hex() == val.lower()
                    ):
                        candidates.append((name, val, pos, pos + sz))
        for child in node:
            _visit(child, ok_hs, ok_ext)

    for proto in pkt_xml.findall("proto"):
        if proto.get("name") in ("ip", "tcp", "tls"):
            _visit(proto)

    merged = merge_ranges(rec["ranges"], len(rec["data"]))
    for fname, val, st, sp in candidates:
        if any(a < sp and st < b for a, b, _ in merged):
            continue
        values[fname] = val
    return values


def load_sii_drop_policy(policy_path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    if "semantic_policy" in raw and isinstance(raw["semantic_policy"], dict):
        return raw["semantic_policy"]
    if "ptgamoe_candidate_fields" in raw:
        return raw
    # CipherSpectrum wrapper references cstnet26 normative policy in sibling file
    sibling = Path(policy_path).with_name("sii_cstnet26_drop.json")
    if sibling.is_file():
        return json.loads(sibling.read_text(encoding="utf-8"))
    raise ValueError(f"Cannot resolve SII drop candidate fields from {policy_path}")


def dissect_flow_batch_pdml(
    flow_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[bytes]]],
    *,
    tshark_bin: str,
    drop_policy: Dict[str, Any],
    retained_fields: List[str],
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, str]], List[Dict[str, str]]]]:
    """Dissect a batch of endpoint-disjoint flows in one streaming TShark PDML pass."""
    executable = shutil.which(tshark_bin) or str(Path(tshark_bin).resolve())
    buf = io.BytesIO()
    writer = dpkt.pcap.Writer(buf, snaplen=262144, linktype=101, nano=True)
    sanitized_flows = []
    total_pkts = 0

    for flow_meta, pkts_meta, raw_ips in flow_items:
        for pm, rip in zip(pkts_meta, raw_ips):
            writer.writepkt(rip, Decimal(str(pm["frame.time_epoch"])))
        total_pkts += len(raw_ips)
        orig = [(dict(pm), rip, 101) for pm, rip in zip(pkts_meta, raw_ips)]
        strict_pkts, _ = sanitize_connection_prefix(orig)
        audit_recs = compute_strict_byte_audit_records(strict_pkts, drop_policy)
        sanitized_flows.append((flow_meta, pkts_meta, raw_ips, audit_recs))

    env = {k: v for k, v in os.environ.items() if k.upper() != "SSLKEYLOGFILE"}
    cmd = [executable, "-n", "-o", "tls.keylog_file:", "-o", "tls.keys_list:", "-r", "-", "-T", "pdml"]
    proc = subprocess.run(
        cmd,
        input=buf.getvalue(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=180,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    xml_iter = ET.iterparse(io.BytesIO(proc.stdout), events=("end",))

    def _next_pkt() -> ET.Element:
        for _, elem in xml_iter:
            if elem.tag == "packet":
                return elem
        raise RuntimeError("Premature end of TShark PDML stream")

    drop_field_list = list(drop_policy["ptgamoe_candidate_fields"])
    outputs = []
    seen_pkt = 0
    for flow_meta, pkts_meta, raw_ips, audit_recs in sanitized_flows:
        idx_rows, drop_rows, ret_rows = [], [], []
        for rank, (pm, rip, rec) in enumerate(zip(pkts_meta, raw_ips, audit_recs)):
            seen_pkt += 1
            pkt_xml = _next_pkt()
            ret_vals = extract_retained_fields(pkt_xml, retained_fields)
            drop_vals_present = project_strict_drop_fields(pkt_xml, rip, rec, drop_policy)
            drop_vals = {f: drop_vals_present.get(f, "") for f in drop_field_list}
            idx_rows.append({
                "flow_id": flow_meta["flow_id"],
                "label_id": int(flow_meta["label_id"]),
                "packet_id": pm["packet_id"],
                "packet_rank": rank,
                "original_frame_number": pm["original_frame_number"],
            })
            drop_rows.append(drop_vals)
            ret_rows.append(ret_vals)
            pkt_xml.clear()
        outputs.append((idx_rows, drop_rows, ret_rows))

    if seen_pkt != total_pkts:
        raise RuntimeError(f"Expected {total_pkts} PDML packets, parsed {seen_pkt}")
    return outputs


def load_retained_field_list(schema_yaml_path: Path) -> List[str]:
    cfg = yaml.safe_load(Path(schema_yaml_path).read_text(encoding="utf-8"))["field_embedding_config"]
    return [
        f
        for f in cfg
        if f.startswith(("ip.", "tcp.", "tls.")) and f not in ("tcp.stream", "tcp.reassembled_segments")
    ]
