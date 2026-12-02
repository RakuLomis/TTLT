"""End-to-end smoke test for PTGAMoEv2 (`ptgamoe` package + `train.py` + `evaluate.py`)."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from evaluate import parse_args as parse_eval_args, run_evaluation
from train import parse_args as parse_train_args, run_training


def _write_synthetic_dataset(root: Path, num_classes: int = 3, flows_per_split: int = 6) -> None:
    root.mkdir(parents=True, exist_ok=True)
    label_map = {f"app_{c}": c for c in range(num_classes)}
    (root / "label_map.json").write_text(json.dumps(label_map), encoding="utf-8")

    fields = [
        "ip.version", "ip.hdr_len", "ip.dsfield", "ip.len", "ip.id", "ip.flags", "ip.flags.df", "ip.ttl", "ip.proto",
        "tcp.len", "tcp.seq", "tcp.seq_raw", "tcp.ack", "tcp.ack_raw", "tcp.hdr_len", "tcp.flags", "tcp.flags.ack",
        "tcp.flags.push", "tcp.flags.syn", "tcp.flags.fin", "tcp.flags.reset", "tcp.window_size_value", "tcp.option_len",
        "tcp.options.timestamp.tsval", "tcp.options.timestamp.tsecr",
        "tls.record.content_type", "tls.record.version", "tls.record.length",
        "tls.handshake.type", "tls.handshake.length", "tls.handshake.ciphersuite",
        "tls.handshake.extensions_length", "tls.handshake.extension.type", "tls.handshake.extension.len",
    ]
    drop_dir = root / "drop"
    drop_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        with gzip.open(drop_dir / f"{split}.fields.csv.gz", "wt", encoding="utf-8", newline="") as ff, gzip.open(
            drop_dir / f"{split}.index.csv.gz", "wt", encoding="utf-8", newline=""
        ) as fi:
            wf = csv.DictWriter(ff, fieldnames=fields)
            wf.writeheader()
            wi = csv.DictWriter(fi, fieldnames=["flow_id", "label_id", "packet_id", "packet_rank", "original_frame_number"])
            wi.writeheader()

            for fl_i in range(flows_per_split):
                cls = fl_i % num_classes
                fid = f"{split}_flow_{fl_i:03d}"
                base_seq_c = 0x10000000 + fl_i * 1000
                base_seq_s = 0x50000000 + fl_i * 2000
                for rk in range(8):
                    is_srv = rk in (1, 4, 5, 7)
                    has_tls = rk in (3, 4, 5, 6)
                    is_hs = rk in (3, 4)
                    tcp_payload = 0 if rk in (0, 1, 2, 7) else (180 + 90 * cls + 20 * rk)
                    ip_total = 52 + tcp_payload
                    seq_v = base_seq_s + rk * 120 if is_srv else base_seq_c + rk * 80
                    ack_v = base_seq_c + rk * 80 if is_srv else base_seq_s + rk * 120

                    row = {k: "" for k in fields}
                    row.update({
                        "ip.version": "4",
                        "ip.hdr_len": "14",
                        "ip.dsfield": "00",
                        "ip.len": f"{ip_total:04x}",
                        "ip.id": f"{(0x1200 + fl_i * 10 + rk):04x}",
                        "ip.flags": "02",
                        "ip.flags.df": "1",
                        "ip.ttl": "40" if not is_srv else f"{(52 + cls * 4):02x}",
                        "ip.proto": "06",
                        "tcp.len": str(tcp_payload),
                        "tcp.seq": f"{seq_v:08x}",
                        "tcp.seq_raw": f"{seq_v:08x}",
                        "tcp.ack": f"{ack_v:08x}",
                        "tcp.ack_raw": f"{ack_v:08x}",
                        "tcp.hdr_len": "20",
                        "tcp.flags": "0018" if tcp_payload > 0 else "0010",
                        "tcp.flags.ack": "1" if rk > 0 else "0",
                        "tcp.flags.push": "1" if tcp_payload > 0 else "0",
                        "tcp.flags.syn": "1" if rk in (0, 1) else "0",
                        "tcp.flags.fin": "0",
                        "tcp.flags.reset": "0",
                        "tcp.window_size_value": f"{(512 + cls * 128):04x}",
                        "tcp.option_len": "0c",
                        "tcp.options.timestamp.tsval": f"{(10000 + rk * 25):08x}",
                        "tcp.options.timestamp.tsecr": f"{(9000 + rk * 25):08x}",
                    })
                    if has_tls:
                        row["tls.record.content_type"] = "16" if is_hs else "17"
                        row["tls.record.version"] = "0303"
                        row["tls.record.length"] = f"{max(tcp_payload - 5, 16):04x}"
                    if is_hs:
                        row["tls.handshake.type"] = "02" if is_srv else "01"
                        row["tls.handshake.length"] = f"{max(tcp_payload - 9, 12):04x}"
                        row["tls.handshake.ciphersuite"] = ("1301", "1302", "1303")[cls % 3]
                        row["tls.handshake.extensions_length"] = "0040"
                        row["tls.handshake.extension.type"] = "002b"
                        row["tls.handshake.extension.len"] = "0002"

                    wf.writerow(row)
                    wi.writerow({
                        "flow_id": fid,
                        "label_id": cls,
                        "packet_id": f"{fid}_p{rk}",
                        "packet_rank": rk,
                        "original_frame_number": rk + 1,
                    })


class SmokePipelineTest(unittest.TestCase):
    def test_train_and_evaluate_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            data_dir = tpath / "synth_data"
            out_dir = tpath / "run_t0"
            _write_synthetic_dataset(data_dir)

            tr_summary = run_training(
                parse_train_args([
                    "--data-dir", str(data_dir),
                    "--out-dir", str(out_dir),
                    "--condition", "drop",
                    "--prefix-k", "64",
                    "--graph-variant", "T0",
                    "--seeds", "42",
                    "--epochs", "2",
                    "--patience", "2",
                    "--batch-flows", "4",
                    "--device", "cpu",
                ])
            )
            self.assertGreater(tr_summary["parameters"], 100_000)
            self.assertTrue((out_dir / "seed_42.pt").is_file())
            self.assertTrue((out_dir / "predictions.npz").is_file())

            ev_test = run_evaluation(
                parse_eval_args(["--ckpt-dir", str(out_dir), "--mode", "test", "--device", "cpu"])
            )
            self.assertEqual(ev_test["test_f1_mean_pct"], tr_summary["test_f1_mean_pct"])

            ev_pfi = run_evaluation(
                parse_eval_args(["--ckpt-dir", str(out_dir), "--mode", "pfi", "--permutations", "2", "--device", "cpu"])
            )
            self.assertIn("spearman_expert_ngi_vs_pfi_rms", ev_pfi)

            ev_lat = run_evaluation(
                parse_eval_args([
                    "--ckpt-dir", str(out_dir), "--mode", "latency",
                    "--batch-flows", "2", "--warmup-batches", "1", "--timed-batches", "3", "--device", "cpu",
                ])
            )
            self.assertGreater(ev_lat["device_forward_flows_per_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
