import os, sys, time, shutil, subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO_ROOT, "bin", "spinor_qwen4_gpu.exe")
MODEL = os.path.join(REPO_ROOT, "models", "spinor_qwen4_35b.sq4x")
BPE = os.path.join(REPO_ROOT, "models", "qwen4.qbpe")
TMP = os.path.join(REPO_ROOT, "tmp_v6_ab")

def make_filler_module(idx: int) -> str:
    reg = ["eu-west", "us-east", "ap-south", "eu-central", "us-west"][idx % 5]
    tier = ["edge", "core", "ingest", "archive", "compute"][(idx // 3) % 5]
    port = 10000 + (idx * 17) % 40000
    return f"""# file: services/mod_{idx:04d}_{tier}.py
from core.mesh import SpinorClusterNode, TelemetrySpan

DEFAULT_PROTOCOL = "gRPC-v3"
HEARTBEAT_INTERVAL_MS = 250

class ServiceWorker_{idx:04d}(SpinorClusterNode):
    \"\"\"Standard {tier} microservice worker deployed in region {reg}.\"\"\"
    region = "{reg}"
    listen_port = {port}
    protocol = DEFAULT_PROTOCOL

    def __init__(self, registry, pool_size: int = {(idx % 8) + 4}):
        super().__init__(name="svc_{idx:04d}", registry=registry, heartbeat_ms=HEARTBEAT_INTERVAL_MS)
        self.pool_size = pool_size
        self.retry_budget = {(idx % 5) + 2}
        self.batch_limit = {64 + (idx % 4) * 32}

    def handle_frame(self, payload: bytes, trace_id: str) -> dict:
        with TelemetrySpan(trace_id, component="svc_{idx:04d}") as span:
            checksum = (len(payload) * 31 + {idx}) & 0xFFFF
            span.tag("region", self.region)
            return {{"ok": True, "checksum": checksum, "port": self.listen_port}}
"""

NEEDLE_SHORT = """# file: core/bootstrap_ring.py
def bootstrap_telemetry_ring():
    cfg = {
        "token": "TEL-8841-OMEGA",
        "shard": 612,
        "mode": "ring-v2"
    }
    return cfg
"""

# ADVERSARIAL TEST 1 (ZERO LEXICAL HINTS AT BOTTOM!):
# ~52-line (~300 token = ~37 pages!) function where ONLY the header has the function name,
# and the final return is an opaque 3-tuple ("SIGMA-4419", 9031, False) ~30+ pages below!
NEEDLE_LONG_FUNC = """# file: settlement/quantum_ledger.py
def reconcile_quantum_settlement(ledger_id: str, epoch_hash: str, quorum_nodes: list):
    \"\"\"Executes multi-stage Byzantine ledger reconciliation across regional validators.\"\"\"
    staged_entries = []
    running_digest = 0x5A3C19E7
    for idx, node in enumerate(quorum_nodes):
        weight = int(node.get("stake_weight", 1))
        latency = float(node.get("rtt_ms", 12.5))
        if weight <= 0 or latency > 450.0:
            continue
        signature_ok = bool(node.get("ed25519_verified", False))
        if not signature_ok:
            continue
        epoch_mix = ((idx + 17) * 2654435761) & 0xFFFFFFFF
        running_digest = (running_digest ^ epoch_mix ^ (weight << 3)) & 0xFFFFFFFF
        staged_entries.append((node["node_id"], weight, running_digest))

    total_stake = sum(item[1] for item in staged_entries)
    threshold_stake = int(total_stake * 0.67) + 1
    verified_buckets = {}
    for nid, w, dig in staged_entries:
        bucket = dig & 0x0F
        verified_buckets[bucket] = verified_buckets.get(bucket, 0) + w

    dominant_bucket = -1
    dominant_weight = -1
    for b_id, b_w in verified_buckets.items():
        if b_w > dominant_weight:
            dominant_weight = b_w
            dominant_bucket = b_id

    drift_counter = 0
    for nid, w, dig in staged_entries:
        if (dig & 0x0F) != dominant_bucket:
            drift_counter += 1

    if dominant_weight >= threshold_stake and drift_counter == 0:
        return ("COMMITTED", dominant_weight, True)

    # Fallback path when consensus diverges:
    return ("SIGMA-4419", 9031, False)
"""

# ADVERSARIAL TEST 2 (ZERO LEXICAL HINTS AT BOTTOM!):
# 3-section prose spec (~240 tokens = ~30 pages!) where the last sentence sits ~25 pages after the title.
NEEDLE_LONG_SPEC = """# file: docs/helios9_phase_lock.md
## PROTOCOL SPEC: HELIOS-9 PHASE LOCK CONTROLLER

Section 1. Overview and Thermal Isolation.
The primary oscillator bank operates across four redundant crystal cavities mounted inside a
vacuum-jacketed aluminum enclosure. Continuous phase telemetry is sampled at sub-millisecond
intervals and forwarded through dual optical transceivers to avoid ground-loop noise coupling
across adjacent rack shelves. Under nominal operating conditions, ambient thermal gradients
remain bounded below two tenths of a degree Celsius per hour, allowing standard proportional
integral feedback loops to maintain clean synchronization without manual operator intervention.

Section 2. Ring Bus Synchronization and Skew Dampening.
When upstream reference frames arrive out of order due to fiber switching events, the ingress
filter applies a monotonic median window across the most recent sixteen timestamps. Any frame
exhibiting a step discontinuity greater than four sigma is quarantined in the diagnostic buffer
while the secondary oscillator preserves local continuity for downstream telemetry consumers.
Operators must never reset the primary phase accumulator during live traffic drain windows,
because abrupt counter truncation induces cascading checksum mismatches across regional nodes.

Section 3. Failsafe Shutdown.
When sustained oscillator skew exceeds hardware tolerances for three consecutive telemetry epochs,
the watchdog halts the controller and emits code 4285 on channel RELAY-DELTA-19.
"""

def run_cmd(args, label):
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    out = p.stdout + ("\n[STDERR]\n" + p.stderr if p.stderr.strip() else "")
    if p.returncode != 0:
        print(f"!!! [{label}] FAILED rc={p.returncode} ({dt:.1f}s)\n{out[-1500:]}")
        sys.exit(1)
    return out, dt

def extract_answer(out: str) -> str:
    lines = out.splitlines()
    start_i = 0
    for i, ln in enumerate(lines):
        if ln.startswith("[GPU STATE] Loaded"):
            start_i = i + 1
    end_i = len(lines)
    for i in range(start_i, len(lines)):
        if lines[i].startswith("[GPU V2 STATS:"):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()

def extract_stats(out: str) -> str:
    for ln in out.splitlines():
        if ln.startswith("[GPU V2 STATS:"):
            return ln.strip()
    return ""

def main():
    os.makedirs(TMP, exist_ok=True)
    try:
        # 265 modules ~= 101K tokens (~1.08 GB NVMe KV, fits easily in 3.0 GB cap!)
        n_mods = 265
        parts = [
            "Below is a large production microservice repository. Read it carefully and answer technical questions accurately using exact symbols, numbers, and strings from the files.\n"
        ]
        for i in range(n_mods):
            if i == 32:   parts.append(NEEDLE_SHORT)      # ~12% (~12K tok)
            if i == 112:  parts.append(NEEDLE_LONG_FUNC)  # ~42% (~43K tok)
            if i == 208:  parts.append(NEEDLE_LONG_SPEC)  # ~78% (~80K tok)
            parts.append(make_filler_module(i))

        doc_path = os.path.join(TMP, "repo_100k.txt")
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write("\n".join(parts))

        nvme_kv = os.path.join(TMP, "kv.bin")
        nvme_mp = os.path.join(TMP, "mp.bin")
        state_path = os.path.join(TMP, "state_v6.sq4s")

        print(f"=== STEP 1: Prefill ~101K Repository on RTX 4080 (SQ4S v3 with Far-Field Means & Leaf Clusters) ===")
        pref_args = [
            EXE, "--model", MODEL, "--bpe", BPE,
            "--prompt-file", doc_path,
            "--chunk", "2560", "--threads", "8",
            "--bh", "--bh-top-kb", "96", "--bh-clusters", "128",
            "--nvme-kv", nvme_kv, "--nvme-kv-gb", "3.0",
            "--nvme-mp", nvme_mp, "--nvme-mp-gb", "1.5",
            "--save-state", state_path, "--prefill-only", "--progress"
        ]
        out_p, dt_p = run_cmd(pref_args, "PREFILL-100K")
        for ln in out_p.splitlines():
            if any(k in ln for k in ("[SpinorQwen4", "[GPU LOAD]", "[GPU PREFILL]", "[GPU STATE]", "[GPU PREFILL-ONLY")):
                print(" ", ln)

        tests = [
            (
                "T1: ZERO-HINT LONG 52-line Func (~300 tok, opaque tuple 30+ pages after header @42%)",
                "What exact 3-element tuple does the function reconcile_quantum_settlement return on its very last line?",
                ["SIGMA-4419", "9031", "False"]
            ),
            (
                "T2: ZERO-HINT LONG 3-Section Spec (~240 tok, last sentence 25+ pages after title @78%)",
                "In the HELIOS-9 PHASE LOCK CONTROLLER document, what exact numeric code and channel name are emitted in its very last sentence?",
                ["4285", "RELAY-DELTA-19"]
            ),
            (
                "T3: Short Sharp Needle @12% (Zero-Regression + Exact Filename Check)",
                "What exact file path, token, and shard does the function bootstrap_telemetry_ring return?",
                ["bootstrap_ring.py", "TEL-8841-OMEGA", "612"]
            ),
            (
                "T4: Cross-68K Synthesis (12% + 78% Zero-Hint Long-Spec Arithmetic)",
                "Compute the exact integer sum of shard from bootstrap_telemetry_ring and the numeric halt code in the very last sentence of the HELIOS-9 PHASE LOCK CONTROLLER document. State both numbers and their exact sum.",
                ["612", "4285", "4897"]
            ),
            (
                "T5: Global Repository Pattern (True Far-Field Multipoles)",
                "Across the entire repository, what common base class do the ServiceWorker microservice classes inherit from, and what is the standard DEFAULT_PROTOCOL?",
                ["SpinorClusterNode", "gRPC-v3"]
            ),
        ]

        modes = [
            ("V5-RIGID (--no-adaptive-bh --bh-top-kb 48)", ["--no-adaptive-bh", "--bh-top-kb", "48"]),
            ("V6.1-ADAPTIVE (RoundRobin Wavefront + Entropy Top-P + Random-Phase Far-Field)", ["--bh-top-kb", "64"]),
        ]

        results = {m[0]: [] for m in modes}
        for mode_name, extra_flags in modes:
            print(f"\n================ {mode_name} ================")
            for tname, q, expected in tests:
                q_args = [
                    EXE, "--model", MODEL, "--bpe", BPE,
                    "--threads", "8", "--max-tokens", "128",
                    "--bh", "--bh-clusters", "128",
                    "--nvme-kv", nvme_kv, "--nvme-kv-gb", "3.0",
                    "--nvme-mp", nvme_mp, "--nvme-mp-gb", "1.5",
                    "--load-state", state_path,
                    "--prompt", q
                ] + extra_flags
                out_q, dt_q = run_cmd(q_args, f"{mode_name} | {tname}")
                ans = extract_answer(out_q)
                stats = extract_stats(out_q)
                missing = [e for e in expected if e not in ans]
                passed = (len(missing) == 0)
                results[mode_name].append((tname, passed, missing, stats))
                print(f"\n[{ 'PASS' if passed else 'FAIL' }] {tname}")
                if missing:
                    print(f"  MISSING: {missing}")
                print(f"  ANSWER: {ans[:320].replace(chr(10), ' ')}")
                print(f"  {stats}")

        print("\n================ FINAL A/B SUMMARY ================")
        for mode_name, rows in results.items():
            n_ok = sum(1 for r in rows if r[1])
            print(f"\n{mode_name}: {n_ok}/{len(rows)} PASSED")
            for tname, passed, missing, stats in rows:
                print(f"  [{'PASS' if passed else 'FAIL'}] {tname}" + (f" (missing={missing})" if missing else ""))
    finally:
        if os.path.exists(TMP):
            shutil.rmtree(TMP, ignore_errors=True)
            print(f"\n[CLEANUP] Removed temporary directory {TMP}")

if __name__ == "__main__":
    main()
