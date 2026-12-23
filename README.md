# Treat Traffic Like Trees (TTLT): PTGAMoE

Official PyTorch implementation of **PTGAMoE** (*Treat Traffic Like Trees: A Semantic-Preserving Hierarchical Graph-Based Expert Framework for Encrypted Traffic Analysis*).

PTGAMoE models encrypted TCP/TLS traffic under strict **bounded-prefix ($K \le 64$), capture-group-disjoint, and Strong-Identification-Information-excised (`w/o SII`)** conditions through a three-stage framework:
1. **Presence-Aware Field Encoding & Offset Normalization**: Physically excises link-layer headers (`eth.*`), IP/port endpoints, checksums, and TLS SNI/session identifiers prior to graph construction; normalizes transport/network counters into causal prefix-internal relative offsets; and encodes numerical fields with explicit missingness tokens (`PresenceNumericalEmbedding`).
2. **Layer-Wise Protocol Tree Graphs (PTGs) & Protocol-Aligned MoE**: Compiles static RFC-derived PTG templates with abstract structural containers and two-hop virtual sinks across five specialized protocol-subtree GAT experts (`IP`, `TCP Core`, `TCP Options`, `TLS Record`, `TLS Handshake`), fused via cooperative soft-gated routing with anti-collapse regularization.
3. **Decoupled Dual-Scale Flow Readout**: Pairs five-view direction- and handshake-aware packet pooling (`DirectionAwarePacketPoolHead`) with a $9$-stage directional sequence and $8$-bin `QuantilePLE` gated-residual branch (`DirectionalPLEStageHead`) via parameter-free additive logit fusion.

---

## Repository Structure

```text
TTLT/
├── configs/
│   ├── fields_embedding_configs_v1.yaml    # 76 Wireshark/RFC protocol field definitions & dimensions
│   ├── sii_cstnet26_drop.json              # Strict w/o SII field & TLS extension policy (CSTNET-TLS1.3)
│   ├── sii_cipherspectrum_drop.json        # Strict w/o SII policy wrapper (CipherSpectrum)
│   └── splits/                             # Capture-group-disjoint benchmark split manifests & label maps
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
Organize raw captures by class (`<raw_root>/<class_name>/*.pcap`), then extract capture-group-disjoint strict `w/o SII` (`drop`) and paired `w/ SII` (`retained`) tables:

```bash
# Benchmark preset (automatically binds official capture-group-disjoint split manifest)
python preprocess.py --raw-root /path/to/CSTNET-TLS1.3 --out-dir data/cstnet26 --dataset cstnet-tls1.3
python preprocess.py --raw-root /path/to/CipherSpectrum --out-dir data/cipherspectrum --dataset cipherspectrum

# Custom dataset (stratified 8:1:1 capture-disjoint split)
python preprocess.py --raw-root /path/to/custom_pcaps --out-dir data/custom --dataset custom --prefix-k 64
```

### 2. Train PTGAMoE
Train the default strict `w/o SII` (`drop`, `T0`, $K=64$) model across three seeds (`42, 43, 44`) with validation early stopping:

```bash
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_t0_nosii --condition drop --prefix-k 64
```

Controlled ablation and early-classification flags:
```bash
# Paired w/ SII evaluation
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_t0_sii --condition retained

# Bounded-prefix early classification (K in {5, 8, 16, 32, 64})
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_k5 --prefix-k 5

# PTG topology ablations (T0..T6)
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_t5 --graph-variant T5

# Expert specialization & routing ablations (F1 = F-Mean, F2 = F-Concat, --share-backbone = S-Shared, --no-field-gates = G-NoGate)
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_fmean --fusion-mode F1
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_fconcat --fusion-mode F2

# Dual-scale readout ablations (joint, packet_only, stage_only)
python train.py --data-dir data/cstnet26 --out-dir outputs/cstnet26_pktonly --scale-mode packet_only
```

### 3. Evaluate, Interpretability (`NGI/GCR + PFI`), and Latency Profiling

```bash
# Locked test-split accuracy, Macro-F1, and per-class report
python evaluate.py --ckpt-dir outputs/cstnet26_t0_nosii --mode test

# Within-expert Normalized Gate Importance (NGI), Uniform Lift, GCR, and Stratified PFI
python evaluate.py --ckpt-dir outputs/cstnet26_t0_nosii --mode pfi --permutations 5

# Multi-boundary inference latency (P50/P95 ms) and throughput (flows/s)
python evaluate.py --ckpt-dir outputs/cstnet26_t0_nosii --mode latency --batch-flows 8
```

### 4. Quick Verification Test

```bash
python -m unittest tests/test_smoke_pipeline.py
```
