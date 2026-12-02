# PTGAMoE v2: Protocol Tree Graph Attention with Mixture of Experts

Official implementation of **PTGAMoE** (*Treat Traffic Like Trees: A Semantic-Preserving Hierarchical Graph-Based Expert Framework for Encrypted Traffic Analysis*).

PTGAMoE models encrypted TCP/TLS traffic under strict **bounded-prefix ($K \le 64$), session-disjoint, and Strong-Identification-Information-free (`w/o SII`)** conditions through a three-stage pipeline:
1. **Type-, Offset-, and Presence-Aware Field Encoding**: Physically excises link-layer headers (`eth.*`), IP/port endpoints, checksums, and TLS SNI/session identifiers prior to graph construction; normalizes transport/network counters into causal intra-flow modular offsets; and encodes numerical fields with explicit missingness tokens (`PresenceNumericalEmbedding`).
2. **Protocol-Aligned PTG-GAT & Cooperative Soft-Gated MoE**: Compiles static RFC-derived Protocol Tree Graphs (PTGs) with structural abstract nodes and a $2$-hop virtual sink across five specialized protocol-subtree experts (`ip`, `tcp_core`, `tcp_options`, `tls_record`, `tls_handshake`), fused via cooperative sigmoid routing with anti-collapse regularization.
3. **Decoupled Dual-Scale Flow Readout**: Combines five-view direction/handshake-aware packet pooling (`DirectionAwarePacketPoolHead`) with a $9$-stage directional sequence and $8$-bin `QuantilePLE` gated-residual branch (`DirectionalPLEStageHead`) via parameter-free additive logit fusion.

---

## Repository Structure

```text
PTGAMoEv2/
├── configs/
│   ├── fields_embedding_configs_v1.yaml    # 76 Wireshark/RFC protocol field definitions & dimensions
│   ├── sii_cstnet26_drop.json              # Strict w/o SII field & TLS extension policy (CSTNET-TLS1.3)
│   ├── sii_cipherspectrum_drop.json        # Strict w/o SII policy wrapper (CipherSpectrum)
│   └── splits/                             # Session-disjoint benchmark split manifests & label maps
├── ptgamoe/
│   ├── preprocessing/                      # PCAP flow assembly, SII sanitization, PDML dissection & 9-stage features
│   ├── data/                               # Static PTG compiler (T0–T6), tensor cache & flow-centric batching
│   ├── models/                             # Field embeddings, 5-expert PTG-GAT MoE & dual-scale flow readout
│   └── engine/                             # Stabilized trainer, evaluator, latency profiler & NGI/PFI audit
├── preprocess.py                           # Step 1 CLI: Raw PCAPs -> compressed field/index tables
├── train.py                                # Step 2 CLI: End-to-end training & controlled ablations
├── evaluate.py                             # Step 3 CLI: Locked test evaluation, NGI/PFI & latency profiling
└── tests/
    └── test_smoke_pipeline.py              # End-to-end pipeline smoke test
```

---

## Requirements

- Python $\ge$ 3.10, PyTorch $\ge$ 2.2, PyTorch Geometric $\ge$ 2.5
- Wireshark CLI (`tshark` in `PATH`, required only when running `preprocess.py` on raw PCAPs)

```bash
pip install -r requirements.txt
```

---

## End-to-End Workflow

### 1. Preprocess Raw PCAPs
Organize raw captures by class (`<raw_root>/<class_name>/*.pcap`), then extract session-disjoint strict `w/o SII` (`drop`) and diagnostic `w/ SII` (`retained`) tables:

```bash
# Benchmark preset (automatically binds official session-disjoint split manifest)
python preprocess.py --raw-root /path/to/CSTNET-TLS1.3 --out-dir data/cstnet26 --dataset cstnet-tls1.3
python preprocess.py --raw-root /path/to/CipherSpectrum --out-dir data/cipherspectrum --dataset cipherspectrum

# Custom dataset (stratified 8:1:1 capture-disjoint split)
python preprocess.py --raw-root /path/to/custom_pcaps --out-dir data/custom --dataset custom --prefix-k 64
```

### 2. Train PTGAMoEv2
Train the default strict `w/o SII` (`drop`, `T0`, $K=64$) model across 3 seeds (`42, 43, 44`) with validation early stopping:

```bash
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_t0_nosii --condition drop --prefix-k 64
```

Common ablation and early-classification flags:
```bash
# Paired w/ SII diagnostic run
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_t0_sii --condition retained

# Bounded-prefix early classification (K in {5, 8, 16, 32, 64})
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_k5 --prefix-k 5

# Topology / MoE / Scale ablations (T0..T6, F0..F2, --share-backbone, --no-field-gates, packet_only, stage_only)
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_t5 --graph-variant T5
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_pktonly --scale-mode packet_only
```

### 3. Evaluate, Interpretability (`NGI/GCR + PFI`), and Latency Profiling

```bash
# Locked test-split accuracy, Macro-F1, and per-class report
python evaluate.py --ckpt-dir outputs/cstnet26_t0_nosii --mode test

# Intra-expert Physical Lift L_{m,v}, GCR, and Mask-Preserving Stratified PFI
python evaluate.py --ckpt-dir outputs/cstnet26_t0_nosii --mode pfi --permutations 5

# Multi-boundary inference latency (P50/P95 ms) and throughput (flow/s)
python evaluate.py --ckpt-dir outputs/cstnet26_t0_nosii --mode latency --batch-flows 8
```

### 4. Quick Verification Test

```bash
python -m unittest tests/test_smoke_pipeline.py
```
