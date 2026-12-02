"""In-table protocol feature extraction for PTGAMoEv2 (zero external metadata, zero SII).

All transformations operate strictly on the sanitized packet field table and flow index:
1. Recover IP/port-free packet direction d_i in {+1, -1} and causal in-flow modular offsets
   from (tcp.seq_raw, tcp.ack_raw, ip.id, tsval, tsecr, sack_le, sack_re), eliminating
   connection-specific random initial sequence/timestamp memorization.
2. Identify informative packets (tcp.len > 0 or any observed TLS field) so payload-free
   bare TCP ACKs do not inject label noise into auxiliary packet supervision.
3. Extract directional 9-stage sequence features (9 x 48) and prefix burst/slot/CUMUL
   summary features (387-D) strictly within the causal K-packet prefix.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

MOD32 = 1 << 32
MOD31 = 1 << 31
MOD16 = 1 << 16

STAGES_9 = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (5, 8), (8, 16), (16, 32), (32, 64),
)
MACRO_WINDOWS = ((0, 64), (0, 5), (5, 16), (16, 64))
EARLY_SLOTS = 12
BURST_SLOTS = 12
CUMUL_POINTS = 16

TLS_VISIBLE_CANDIDATES = (
    "tls.record.content_type",
    "tls.record.version",
    "tls.record.length",
    "tls.handshake.type",
    "tls.handshake.length",
    "tls.handshake.version",
    "tls.handshake.ciphersuite",
    "tls.handshake.comp_method",
    "tls.handshake.extensions_length",
    "tls.handshake.extension.type",
    "tls.handshake.extension.len",
    "tls.handshake.cipher_suites_length",
    "tls.handshake.comp_methods_length",
    "tls.handshake.extensions_alpn_str",
    "tls.handshake.sig_hash_alg_len",
    "tls.handshake.sig_hash_alg",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hex_col_to_int64(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Return (values_int64, present_bool) for a hexadecimal string Series."""
    s = series.astype(str).str.strip()
    present = s.ne("").to_numpy(dtype=bool)
    out = np.zeros(len(s), dtype=np.int64)
    if present.any():
        valid_vals = [
            int(v.split(".")[0].lower().replace("0x", ""), 16)
            for v in s.iloc[np.flatnonzero(present)]
        ]
        out[present] = np.asarray(valid_vals, dtype=np.int64)
    return out, present


def _dec_col_to_int64(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Return (values_int64, present_bool) for a decimal string Series."""
    s = series.astype(str).str.strip()
    present = s.ne("").to_numpy(dtype=bool)
    out = np.zeros(len(s), dtype=np.int64)
    if present.any():
        out[present] = s.iloc[np.flatnonzero(present)].astype(np.int64).to_numpy()
    return out, present


def _timestamp_opt_to_tsval(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 32-bit TSval from raw 20-hex-char tcp.options.timestamp (080a...)."""
    s = series.astype(str).str.strip().str.lower().str.replace("0x", "", regex=False)
    valid = (s.str.len() == 20) & s.str.startswith("080a")
    present = valid.to_numpy(dtype=bool)
    out = np.zeros(len(s), dtype=np.int64)
    if present.any():
        vals = [int(v[4:12], 16) for v in s.iloc[np.flatnonzero(present)]]
        out[present] = np.asarray(vals, dtype=np.int64)
    return out, present


def _mod32_abs(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    d = (a - b) % MOD32
    return np.minimum(d, MOD32 - d)


def _mod32_signed(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    return ((a - b + MOD31) % MOD32) - MOD31


def infer_flow_direction_and_rel_counters(
    seq_raw: np.ndarray,
    ack_raw: np.ndarray,
    ack_flag: np.ndarray,
    tcp_len: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer relative direction d_t in {+1, -1} and relative byte progress for one flow."""
    n = len(seq_raw)
    s_pos = int(seq_raw[0])
    s_neg: int | None = int(ack_raw[0]) if (ack_flag[0] == 1 and ack_raw[0] != 0) else None

    if s_neg is None:
        for t in range(1, n):
            if _mod32_abs(int(seq_raw[t]), s_pos) > (1 << 20):
                s_neg = int(seq_raw[t])
                break
            if ack_flag[t] == 1 and _mod32_abs(int(ack_raw[t]), (s_pos + 1) % MOD32) <= (1 << 16):
                if int(seq_raw[t]) != s_pos:
                    s_neg = int(seq_raw[t])
                    break

    if s_neg is None:
        d_hat = np.ones(n, dtype=np.int8)
        rel_seq = np.maximum(0, _mod32_signed(seq_raw, s_pos))
        rel_ack = np.zeros(n, dtype=np.int64)
    else:
        dp = _mod32_abs(seq_raw, s_pos) + np.where(ack_flag == 1, _mod32_abs(ack_raw, s_neg), 0)
        dn = _mod32_abs(seq_raw, s_neg) + np.where(ack_flag == 1, _mod32_abs(ack_raw, s_pos), 0)
        d_hat = np.where(dp <= dn, 1, -1).astype(np.int8)
        own_anchor = np.where(d_hat == 1, s_pos, s_neg)
        peer_anchor = np.where(d_hat == 1, s_neg, s_pos)
        rel_seq = np.maximum(0, _mod32_signed(seq_raw, own_anchor))
        rel_ack = np.where(
            ack_flag == 1,
            np.maximum(0, _mod32_signed(ack_raw, peer_anchor)),
            0,
        )

    step_seq = np.zeros(n, dtype=np.int64)
    step_ack = np.zeros(n, dtype=np.int64)
    for side in (1, -1):
        pos = np.flatnonzero(d_hat == side)
        if len(pos) > 1:
            step_seq[pos[1:]] = np.maximum(0, rel_seq[pos[1:]] - rel_seq[pos[:-1]])
            step_ack[pos[1:]] = np.maximum(0, rel_ack[pos[1:]] - rel_ack[pos[:-1]])
    _ = tcp_len
    return d_hat, rel_seq, rel_ack, step_seq, step_ack


def compute_packet_relative_numerical_columns(
    df: pd.DataFrame,
    flow_col: str = "stream_id",
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Compute relative counter columns, informative packet mask, and direction sign."""
    n = len(df)
    seq_raw, p_seq = _hex_col_to_int64(df["tcp.seq_raw"]) if "tcp.seq_raw" in df.columns else _hex_col_to_int64(df["tcp.seq"])
    ack_raw, p_ack = _hex_col_to_int64(df["tcp.ack_raw"]) if "tcp.ack_raw" in df.columns else _hex_col_to_int64(df["tcp.ack"])
    ack_flag, _ = _dec_col_to_int64(df["tcp.flags.ack"]) if "tcp.flags.ack" in df.columns else (np.ones(n, dtype=np.int64), np.ones(n, dtype=bool))
    tcp_len, _ = _dec_col_to_int64(df["tcp.len"])

    ip_id, p_ipid = _hex_col_to_int64(df["ip.id"]) if "ip.id" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    tsval, p_tsval = _hex_col_to_int64(df["tcp.options.timestamp.tsval"]) if "tcp.options.timestamp.tsval" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    tsecr, p_tsecr = _hex_col_to_int64(df["tcp.options.timestamp.tsecr"]) if "tcp.options.timestamp.tsecr" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    ts_opt, p_tsopt = _timestamp_opt_to_tsval(df["tcp.options.timestamp"]) if "tcp.options.timestamp" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    sack_le, p_sle = _hex_col_to_int64(df["tcp.options.sack_le"]) if "tcp.options.sack_le" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    sack_re, p_sre = _hex_col_to_int64(df["tcp.options.sack_re"]) if "tcp.options.sack_re" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))

    rel_seq_all = np.zeros(n, dtype=np.float32)
    rel_ack_all = np.zeros(n, dtype=np.float32)
    step_seq_all = np.zeros(n, dtype=np.float32)
    step_ack_all = np.zeros(n, dtype=np.float32)
    rel_ipid_all = np.zeros(n, dtype=np.float32)
    rel_tsval_all = np.zeros(n, dtype=np.float32)
    rel_tsecr_all = np.zeros(n, dtype=np.float32)
    rel_tsopt_all = np.zeros(n, dtype=np.float32)
    rel_sack_off_all = np.zeros(n, dtype=np.float32)
    rel_sack_span_all = np.zeros(n, dtype=np.float32)
    dir_all = np.ones(n, dtype=np.float32)

    flow_codes, _ = pd.factorize(df[flow_col].astype(str), sort=False)
    order = np.argsort(flow_codes, kind="mergesort")
    sorted_codes = flow_codes[order]
    splits = np.flatnonzero(np.diff(sorted_codes)) + 1
    groups = np.split(order, splits)

    for idx in groups:
        d_hat, r_seq, r_ack, st_seq, st_ack = infer_flow_direction_and_rel_counters(
            seq_raw[idx], ack_raw[idx], ack_flag[idx], tcp_len[idx]
        )
        dir_all[idx] = d_hat.astype(np.float32)
        rel_seq_all[idx] = r_seq.astype(np.float32)
        rel_ack_all[idx] = r_ack.astype(np.float32)
        step_seq_all[idx] = st_seq.astype(np.float32)
        step_ack_all[idx] = st_ack.astype(np.float32)

        for side in (1, -1):
            sub = idx[d_hat == side]
            if not len(sub):
                continue
            sub_ipid = ip_id[sub]
            nz = sub_ipid != 0
            if nz.any():
                anchor_id = int(sub_ipid[np.flatnonzero(nz)[0]])
                delta_id = np.where(nz, (sub_ipid - anchor_id) % MOD16, 0)
                delta_id = np.where(delta_id > (MOD16 // 2), MOD16 - delta_id, delta_id)
                rel_ipid_all[sub] = delta_id.astype(np.float32)

            for arr, pres, target in (
                (tsval, p_tsval, rel_tsval_all),
                (tsecr, p_tsecr, rel_tsecr_all),
                (ts_opt, p_tsopt, rel_tsopt_all),
            ):
                valid_sub = sub[pres[sub]]
                if len(valid_sub):
                    anchor_ts = int(arr[valid_sub[0]])
                    dt = np.maximum(0, _mod32_signed(arr[valid_sub], anchor_ts))
                    target[valid_sub] = dt.astype(np.float32)

        valid_sle = idx[p_sle[idx]]
        if len(valid_sle):
            off = np.maximum(0, _mod32_signed(sack_le[valid_sle], ack_raw[valid_sle]))
            rel_sack_off_all[valid_sle] = off.astype(np.float32)
        valid_sre = idx[p_sre[idx]]
        if len(valid_sre):
            base_ref = np.where(p_sle[valid_sre], sack_le[valid_sre], ack_raw[valid_sre])
            span = np.maximum(0, _mod32_signed(sack_re[valid_sre], base_ref))
            rel_sack_span_all[valid_sre] = span.astype(np.float32)

    tls_present = np.zeros(n, dtype=bool)
    for col in TLS_VISIBLE_CANDIDATES:
        if col in df.columns:
            tls_present |= df[col].astype(str).str.strip().ne("").to_numpy(dtype=bool)
    informative_mask = (tcp_len > 0) | tls_present

    overrides: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "tcp.seq": (rel_seq_all, p_seq),
        "tcp.seq_raw": (step_seq_all, p_seq),
        "tcp.ack": (rel_ack_all, p_ack),
        "tcp.ack_raw": (step_ack_all, p_ack),
        "ip.id": (rel_ipid_all, p_ipid),
        "tcp.options.timestamp": (rel_tsopt_all, p_tsopt),
        "tcp.options.timestamp.tsval": (rel_tsval_all, p_tsval),
        "tcp.options.timestamp.tsecr": (rel_tsecr_all, p_tsecr),
        "tcp.options.sack_le": (rel_sack_off_all, p_sle),
        "tcp.options.sack_re": (rel_sack_span_all, p_sre),
    }
    return overrides, informative_mask, dir_all


def _safe_stats_1d(arr: np.ndarray) -> list[float]:
    """Return [mean, std, min, max, median, iqr] in log1p space for 1D array."""
    if len(arr) == 0:
        return [0.0] * 6
    la = np.log1p(np.maximum(0.0, arr.astype(np.float64)))
    q25, q50, q75 = np.percentile(la, [25.0, 50.0, 75.0])
    return [
        float(la.mean()),
        float(la.std()),
        float(la.min()),
        float(la.max()),
        float(q50),
        float(q75 - q25),
    ]


@dataclass
class FlowRichTable:
    flow_ids: tuple[str, ...]
    packet_ids: tuple[tuple[str, ...], ...]
    labels: np.ndarray            # [N_flows] int64
    stage_x: np.ndarray           # [N_flows, 9, 48] float32
    stage_mask: np.ndarray        # [N_flows, 9] bool
    summary_x: np.ndarray         # [N_flows, 387] float32


def _col_or_zeros_hex(raw: pd.DataFrame, col: str) -> Tuple[np.ndarray, np.ndarray]:
    if col in raw.columns:
        return _hex_col_to_int64(raw[col])
    n = len(raw)
    return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)


def _col_or_zeros_dec(raw: pd.DataFrame, col: str) -> Tuple[np.ndarray, np.ndarray]:
    if col in raw.columns:
        return _dec_col_to_int64(raw[col])
    n = len(raw)
    return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)


def extract_flow_rich_table_from_dataframes(
    raw: pd.DataFrame,
    index: pd.DataFrame,
    split: str = "split",
) -> FlowRichTable:
    """Extract directional 9-stage (9 x 48) + summary (387-D) features from in-memory tables."""
    raw = raw.reset_index(drop=True)
    index = index.reset_index(drop=True)
    if len(raw) != len(index) or not index.packet_id.is_unique:
        raise ValueError(f"Invalid {split} packet table/index alignment")

    ip_len, _ = _col_or_zeros_hex(raw, "ip.len")
    ip_ttl, _ = _col_or_zeros_hex(raw, "ip.ttl")
    ip_id, _ = _col_or_zeros_hex(raw, "ip.id")
    tcp_len, _ = _col_or_zeros_dec(raw, "tcp.len")
    seq_raw, _ = _col_or_zeros_hex(raw, "tcp.seq_raw") if "tcp.seq_raw" in raw.columns else _col_or_zeros_hex(raw, "tcp.seq")
    ack_raw, _ = _col_or_zeros_hex(raw, "tcp.ack_raw") if "tcp.ack_raw" in raw.columns else _col_or_zeros_hex(raw, "tcp.ack")
    f_ack, _ = _col_or_zeros_dec(raw, "tcp.flags.ack")
    f_psh, _ = _col_or_zeros_dec(raw, "tcp.flags.push")
    f_fin, _ = _col_or_zeros_dec(raw, "tcp.flags.fin")
    f_rst, _ = _col_or_zeros_dec(raw, "tcp.flags.reset")
    win_val, _ = _col_or_zeros_hex(raw, "tcp.window_size_value")
    opt_len, p_opt = _col_or_zeros_hex(raw, "tcp.option_len")
    tsval, p_ts = _col_or_zeros_hex(raw, "tcp.options.timestamp.tsval")
    _, p_sack = _col_or_zeros_hex(raw, "tcp.options.sack_le")

    tls_rec_ct, p_rec_ct = _col_or_zeros_hex(raw, "tls.record.content_type")
    tls_rec_len, p_rec_len = _col_or_zeros_hex(raw, "tls.record.length")
    tls_hs_type, p_hs_type = _col_or_zeros_hex(raw, "tls.handshake.type")
    tls_hs_len, p_hs_len = _col_or_zeros_hex(raw, "tls.handshake.length")
    tls_ext_total_len, p_ext_total = _col_or_zeros_hex(raw, "tls.handshake.extensions_length")
    tls_cs, p_cs = _col_or_zeros_hex(raw, "tls.handshake.ciphersuite")
    tls_ext_type, p_ext_t = _col_or_zeros_hex(raw, "tls.handshake.extension.type")
    tls_ext_len, p_ext_l = _col_or_zeros_hex(raw, "tls.handshake.extension.len")

    hdr_bytes = ip_len - tcp_len
    groups = index.groupby("flow_id", sort=True)

    flow_ids, packet_ids, labels = [], [], []
    stage_list, mask_list, summary_list = [], [], []

    for flow_id, g in groups:
        ii = g.index.to_numpy()
        L = len(ii)
        d_hat, r_seq, r_ack, _, _ = infer_flow_direction_and_rel_counters(
            seq_raw[ii], ack_raw[ii], f_ack[ii], tcp_len[ii]
        )
        fl_ip = ip_len[ii].astype(np.float64)
        fl_tcp = tcp_len[ii].astype(np.float64)
        fl_hdr = hdr_bytes[ii].astype(np.float64)
        fl_psh = f_psh[ii].astype(np.float64)
        fl_fin = f_fin[ii].astype(np.float64)
        fl_rst = f_rst[ii].astype(np.float64)
        fl_win = win_val[ii].astype(np.float64)
        fl_ttl = ip_ttl[ii].astype(np.float64)
        fl_ipid = ip_id[ii]
        fl_opt = np.where(p_opt[ii], opt_len[ii], 0).astype(np.float64)
        fl_pts = p_ts[ii]
        fl_ts = tsval[ii]
        fl_psack = p_sack[ii].astype(np.float64)
        fl_rec_len = np.where(p_rec_len[ii], tls_rec_len[ii], 0).astype(np.float64)
        fl_prec = p_rec_len[ii].astype(np.float64)
        fl_rec_ct = np.where(p_rec_ct[ii], tls_rec_ct[ii], 0)
        fl_hs_len = np.where(p_hs_len[ii], tls_hs_len[ii], 0).astype(np.float64)
        fl_phs = p_hs_type[ii].astype(np.float64)
        fl_hs_t = np.where(p_hs_type[ii], tls_hs_type[ii], 0)

        s_rows = []
        s_mask = np.zeros(len(STAGES_9), dtype=bool)
        for si, (a, b) in enumerate(STAGES_9):
            if a >= L:
                s_rows.append(None)
                continue
            s_mask[si] = True
            sl = slice(a, min(b, L))
            m_len = min(b, L) - a
            d_s = d_hat[sl]
            pos_m = d_s == 1
            neg_m = d_s == -1
            tcp_s = fl_tcp[sl]
            ip_s = fl_ip[sl]
            rec_s = fl_rec_len[sl]

            b_pos = float(tcp_s[pos_m].sum()) if pos_m.any() else 0.0
            b_neg = float(tcp_s[neg_m].sum()) if neg_m.any() else 0.0
            switches = float((d_s[1:] != d_s[:-1]).mean()) if m_len > 1 else 0.0

            row_vec = [
                float(np.log1p(m_len)),
                float(pos_m.mean()),
                switches,
                float(np.log1p(b_pos)),
                float(np.log1p(b_neg)),
                float((b_pos - b_neg) / (b_pos + b_neg + 1.0)),
                *_safe_stats_1d(ip_s),
                *_safe_stats_1d(tcp_s),
                *_safe_stats_1d(tcp_s[pos_m])[:5],
                *_safe_stats_1d(tcp_s[neg_m])[:5],
                float(np.log1p(ip_s[0])),
                float(np.log1p(ip_s[-1])),
                float(np.log1p(tcp_s[0])),
                float(np.log1p(tcp_s[-1])),
                float(d_s[0]),
                float(d_s[-1]),
                float(fl_psh[sl].mean()),
                float(fl_fin[sl].mean()),
                float(fl_rst[sl].mean()),
                float((tcp_s == 0).mean()),
                float((ip_s >= 1400).mean()),
                float(fl_prec[sl].mean()),
                float(np.log1p(rec_s.sum())),
                float(np.log1p(rec_s.max())) if m_len else 0.0,
                float(fl_phs[sl].max()),
                float(np.log1p(fl_hs_len[sl].max())) if m_len else 0.0,
                float(np.log1p(fl_win[sl][pos_m].mean())) if pos_m.any() else 0.0,
                float(np.log1p(fl_win[sl][neg_m].mean())) if neg_m.any() else 0.0,
                float(fl_psack[sl].mean()),
                float(fl_opt[sl].mean() / 40.0),
            ]
            s_rows.append(row_vec)

        stage_dim = len(s_rows[0])
        stage_arr = np.zeros((len(STAGES_9), stage_dim), dtype=np.float32)
        for si, r in enumerate(s_rows):
            if r is not None:
                stage_arr[si] = np.asarray(r, dtype=np.float32)

        summ = []
        for a, b in MACRO_WINDOWS:
            sl = slice(a, min(b, L))
            m_len = max(0, min(b, L) - a)
            summ.append(float(np.log1p(m_len)))
            if m_len > 0:
                d_w = d_hat[sl]
                pm, nm = (d_w == 1), (d_w == -1)
                tcp_w, ip_w = fl_tcp[sl], fl_ip[sl]
                bp = float(tcp_w[pm].sum()) if pm.any() else 0.0
                bn = float(tcp_w[nm].sum()) if nm.any() else 0.0
                summ.extend([
                    float(pm.mean()),
                    float(np.log1p(bp)),
                    float(np.log1p(bn)),
                    float((bp - bn) / (bp + bn + 1.0)),
                    *_safe_stats_1d(ip_w),
                    *_safe_stats_1d(tcp_w),
                    *_safe_stats_1d(tcp_w[pm]),
                    *_safe_stats_1d(tcp_w[nm]),
                    float(fl_psh[sl].mean()),
                    float(fl_fin[sl].mean()),
                    float(fl_rst[sl].mean()),
                    float((tcp_w == 0).mean()),
                    float((ip_w >= 1400).mean()),
                    float(np.log1p(fl_rec_len[sl].sum())),
                ])
            else:
                summ.extend([0.0] * 34)

        slots = np.zeros((EARLY_SLOTS, 9), dtype=np.float32)
        k_early = min(L, EARLY_SLOTS)
        for t in range(k_early):
            slots[t] = [
                float(d_hat[t]),
                float(np.log1p(fl_ip[t])),
                float(np.log1p(fl_tcp[t])),
                float(d_hat[t]) * float(np.log1p(fl_tcp[t])),
                float(fl_psh[t]),
                float(np.log1p(fl_rec_len[t])),
                float(np.log1p(fl_hs_len[t])),
                float(np.log1p(fl_win[t])),
                float(fl_hdr[t] / 80.0),
            ]
        summ.extend(slots.ravel().tolist())

        nz_idx = np.flatnonzero(fl_tcp > 0)
        bursts = []
        if len(nz_idx) > 0:
            cur_dir = int(d_hat[nz_idx[0]])
            cur_bytes = float(fl_tcp[nz_idx[0]])
            cur_pkts = 1
            cur_max = float(fl_tcp[nz_idx[0]])
            cur_psh = float(fl_psh[nz_idx[0]])
            for idx_p in nz_idx[1:]:
                d_p = int(d_hat[idx_p])
                val_p = float(fl_tcp[idx_p])
                if d_p == cur_dir:
                    cur_bytes += val_p
                    cur_pkts += 1
                    cur_max = max(cur_max, val_p)
                    cur_psh += float(fl_psh[idx_p])
                else:
                    bursts.append((cur_dir, cur_bytes, cur_pkts, cur_max, cur_psh))
                    cur_dir, cur_bytes, cur_pkts, cur_max, cur_psh = d_p, val_p, 1, val_p, float(fl_psh[idx_p])
            bursts.append((cur_dir, cur_bytes, cur_pkts, cur_max, cur_psh))

        burst_arr = np.zeros((BURST_SLOTS, 5), dtype=np.float32)
        for bi, (bd, bb, bp_cnt, bm, bpsh) in enumerate(bursts[:BURST_SLOTS]):
            _ = bm
            burst_arr[bi] = [
                float(bd),
                float(np.log1p(bb)),
                float(bd) * float(np.log1p(bb)),
                float(np.log1p(bp_cnt)),
                float(bpsh / max(1, bp_cnt)),
            ]
        summ.append(float(np.log1p(len(bursts))))
        pos_burst_bytes = [b[1] for b in bursts if b[0] == 1]
        neg_burst_bytes = [b[1] for b in bursts if b[0] == -1]
        summ.extend(_safe_stats_1d(np.asarray(pos_burst_bytes, dtype=np.float64))[:5])
        summ.extend(_safe_stats_1d(np.asarray(neg_burst_bytes, dtype=np.float64))[:5])
        summ.extend(burst_arr.ravel().tolist())

        signed_bytes = d_hat.astype(np.float64) * fl_tcp
        cum_signed = np.cumsum(signed_bytes)
        cum_abs = np.cumsum(fl_tcp)
        xp = np.linspace(0.0, 1.0, L)
        xq = np.linspace(0.0, 1.0, CUMUL_POINTS)
        interp_signed = np.interp(xq, xp, cum_signed)
        interp_abs = np.interp(xq, xp, cum_abs)
        summ.extend([float(np.sign(v) * np.log1p(abs(v))) for v in interp_signed])
        summ.extend([float(np.log1p(max(0.0, v))) for v in interp_abs])

        pos_all = d_hat == 1
        neg_all = d_hat == -1
        ttl_pos = float(fl_ttl[pos_all].mean()) if pos_all.any() else 0.0
        ttl_neg = float(fl_ttl[neg_all].mean()) if neg_all.any() else 0.0
        ipid_pos_zero = float((fl_ipid[pos_all] == 0).mean()) if pos_all.any() else 0.0
        ipid_neg_zero = float((fl_ipid[neg_all] == 0).mean()) if neg_all.any() else 0.0
        win_pos_init = float(np.log1p(fl_win[pos_all][0])) if pos_all.any() else 0.0
        win_neg_init = float(np.log1p(fl_win[neg_all][0])) if neg_all.any() else 0.0
        win_pos_max = float(np.log1p(fl_win[pos_all].max())) if pos_all.any() else 0.0
        win_neg_max = float(np.log1p(fl_win[neg_all].max())) if neg_all.any() else 0.0

        ts_spans = []
        for side_m in (pos_all, neg_all):
            valid_ts = fl_ts[side_m & fl_pts]
            if len(valid_ts) >= 2:
                span = max(0, int(_mod32_signed(int(valid_ts[-1]), int(valid_ts[0]))))
                ts_spans.extend([1.0, float(np.log1p(span)), float(np.log1p(span / max(1, len(valid_ts) - 1)))])
            elif len(valid_ts) == 1:
                ts_spans.extend([1.0, 0.0, 0.0])
            else:
                ts_spans.extend([0.0, 0.0, 0.0])

        sh_idx = np.flatnonzero(fl_hs_t == 2)
        ch_idx = np.flatnonzero(fl_hs_t == 1)
        if len(sh_idx) > 0:
            j0 = ii[sh_idx[0]]
            sh_feats = [
                1.0,
                float(np.log1p(tls_hs_len[j0])),
                float(np.log1p(tls_ext_total_len[j0])) if p_ext_total[j0] else 0.0,
                float(tls_cs[j0] == 0x1301),
                float(tls_cs[j0] == 0x1302),
                float(tls_cs[j0] == 0x1303),
                float(tls_ext_type[j0]) / 64.0 if p_ext_t[j0] else 0.0,
                float(np.log1p(tls_ext_len[j0])) if p_ext_l[j0] else 0.0,
            ]
        else:
            sh_feats = [0.0] * 8

        if len(ch_idx) > 0:
            j1 = ii[ch_idx[0]]
            ch_feats = [1.0, float(np.log1p(tls_hs_len[j1])), float(np.log1p(tls_ext_total_len[j1]))]
        else:
            ch_feats = [0.0] * 3

        rec_20 = float((fl_rec_ct == 0x14).sum())
        rec_22 = float((fl_rec_ct == 0x16).sum())
        rec_23 = float((fl_rec_ct == 0x17).sum())
        rec_lens_nz = fl_rec_len[fl_prec > 0]
        rec_stats = _safe_stats_1d(rec_lens_nz)

        summ.extend([
            ttl_pos / 255.0, ttl_neg / 255.0,
            ipid_pos_zero, ipid_neg_zero,
            win_pos_init, win_neg_init, win_pos_max, win_neg_max,
            float(np.log1p(r_seq.max())), float(np.log1p(r_ack.max())),
            *ts_spans,
            *sh_feats,
            *ch_feats,
            float(np.log1p(rec_20)), float(np.log1p(rec_22)), float(np.log1p(rec_23)),
            *rec_stats,
        ])

        flow_ids.append(str(flow_id))
        packet_ids.append(tuple(g.packet_id.astype(str)))
        labels.append(int(g.label_id.iloc[0]))
        stage_list.append(stage_arr)
        mask_list.append(s_mask)
        summary_list.append(np.asarray(summ, dtype=np.float32))

    stage_x = np.stack(stage_list, axis=0)
    stage_mask = np.stack(mask_list, axis=0)
    summary_x = np.stack(summary_list, axis=0)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if not np.isfinite(stage_x).all() or not np.isfinite(summary_x).all():
        raise ValueError(f"Non-finite values in extracted {split} rich flow table")
    return FlowRichTable(tuple(flow_ids), tuple(packet_ids), labels_arr, stage_x, stage_mask, summary_x)


def extract_flow_rich_table(folder: Path, split: str, expected_hashes: Dict[str, str] | None = None) -> FlowRichTable:
    """Extract directional 9-stage + summary features from `{split}.{fields,index}.csv.gz`."""
    values_path = Path(folder) / f"{split}.fields.csv.gz"
    index_path = Path(folder) / f"{split}.index.csv.gz"
    if expected_hashes is not None:
        for p in (values_path, index_path):
            if sha256_file(p) != expected_hashes[p.name]:
                raise ValueError(f"SHA-256 mismatch on {p}")

    wanted_cols = {
        "ip.len", "ip.ttl", "ip.id",
        "tcp.len", "tcp.seq_raw", "tcp.seq", "tcp.ack_raw", "tcp.ack",
        "tcp.flags.ack", "tcp.flags.push", "tcp.flags.fin", "tcp.flags.reset",
        "tcp.window_size_value", "tcp.option_len",
        "tcp.options.timestamp.tsval", "tcp.options.sack_le",
        "tls.record.content_type", "tls.record.length",
        "tls.handshake.type", "tls.handshake.length",
        "tls.handshake.extensions_length", "tls.handshake.ciphersuite",
        "tls.handshake.extension.type", "tls.handshake.extension.len",
    }
    raw = pd.read_csv(values_path, usecols=lambda c: c in wanted_cols, dtype=str, keep_default_na=False)
    index = pd.read_csv(index_path)
    return extract_flow_rich_table_from_dataframes(raw, index, split=split)
