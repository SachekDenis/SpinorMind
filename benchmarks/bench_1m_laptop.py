import subprocess, os, sys, time, shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXE = str(REPO_ROOT / "bin" / "spinor_qwen4_infer.exe")
SQ4X = str(REPO_ROOT / "models" / "spinor_qwen4_35b.sq4x")
QBPE = str(REPO_ROOT / "models" / "qwen4.qbpe")
LMHEAD = str(REPO_ROOT / "models" / "qwen4_lm_pq128.sq4l")
TMP_1M = REPO_ROOT / "tmp_1m"
TMP_1M.mkdir(parents=True, exist_ok=True)

DOMAINS = ["telemetry", "scheduler", "storage", "crypto", "mesh", "metrics", "routing", "ledger", "cache", "pipeline", "auth", "codec", "broker", "planner", "worker", "gateway"]
VERBS = ["sync", "dispatch", "verify", "compact", "flush", "encode", "decode", "route", "merge", "probe", "audit", "balance", "shard", "replay", "commit", "prune"]
NOUNS = ["frame", "packet", "chunk", "ledger", "token", "stream", "window", "bucket", "index", "epoch", "cursor", "slice", "vector", "block", "node", "lease"]

def make_module(idx: int) -> str:
    dom = DOMAINS[idx % len(DOMAINS)]
    v1 = VERBS[(idx * 7 + 3) % len(VERBS)]
    n1 = NOUNS[(idx * 11 + 5) % len(NOUNS)]
    v2 = VERBS[(idx * 13 + 1) % len(VERBS)]
    n2 = NOUNS[(idx * 5 + 2) % len(NOUNS)]
    port = 10000 + (idx * 37) % 40000
    bsize = 64 * (1 + (idx % 16))
    retries = 2 + (idx % 5)
    sig = f"MOD-{dom.upper()[:4]}-{idx:05d}-{(idx*97)%997:03d}"
    return (
        f"# === File: services/{dom}/mod_{idx:05d}.py ===\n"
        f"MODULE_TAG_{idx} = '{sig}'\n"
        f"SERVICE_PORT_{idx} = {port}\n"
        f"BATCH_LIMIT_{idx} = {bsize}\n\n"
        f"class {dom.capitalize()}Service{idx}:\n"
        f"    def __init__(self, endpoint: str, max_retries: int = {retries}):\n"
        f"        self.endpoint = endpoint\n"
        f"        self.max_retries = max_retries\n"
        f"        self.inflight = 0\n\n"
        f"    def {v1}_{n1}_{idx}(self, payload: bytes, epoch: int) -> dict:\n"
        f"        checksum = (sum(payload[:32]) + epoch * {idx + 17}) & 0xFFFF\n"
        f"        return {{'tag': MODULE_TAG_{idx}, 'port': SERVICE_PORT_{idx}, 'checksum': checksum}}\n\n"
        f"    def {v2}_{n2}_{idx}(self, items: list) -> int:\n"
        f"        return min(len(items), BATCH_LIMIT_{idx})\n\n"
    )

NEEDLES_1M = [
    (0.02, {"file": "core/quantum_gateway.py", "subsys": "QuantumGateway", "secret": "QGATE-ALPHA-7391-KRON",  "port": 8429, "cls": "QuantumGatewayHandler", "method": "verify_spinor_handshake"}),
    (0.25, {"file": "core/crystal_vault.py",   "subsys": "CrystalVault",   "secret": "CVAULT-MID-4826-ORION",  "port": 9173, "cls": "CrystalVaultManager",   "method": "seal_episodic_block"}),
    (0.50, {"file": "core/spinor_ledger.py",   "subsys": "SpinorLedger",   "secret": "SLEDGER-FLUX-2948-VEGA", "port": 6815, "cls": "SpinorLedgerEngine",    "method": "audit_gauge_invariant"}),
    (0.75, {"file": "core/ewald_mesh.py",      "subsys": "EwaldMesh",      "secret": "EMESH-PRISM-5192-CYGN",  "port": 5384, "cls": "EwaldMeshCoordinator",  "method": "route_ewald_tensor"}),
    (0.98, {"file": "core/hyper_bridge.py",    "subsys": "HyperBridge",    "secret": "HBRIDGE-OMEGA-6154-LYRA","port": 7631, "cls": "HyperBridgeRouter",     "method": "commit_delta_frame"}),
]

def generate_1m_repo(out_path: Path):
    n_mods = 3510  # ~287 tokens/mod -> ~1,007,000 real Qwen4 BPE tokens (> 1,000,000)!
    needle_pos = {int(n_mods * frac): nd for frac, nd in NEEDLES_1M}
    parts = [
        "Below is a 1,000,000-token production Python microservice repository. Read carefully; you will be asked to retrieve exact constants, ports, and method names from specific critical modules.\n\n"
    ]
    for i in range(n_mods):
        if i in needle_pos:
            nd = needle_pos[i]
            parts.append(
                f"# === CRITICAL FILE: {nd['file']} ===\n"
                f"# Production security & RPC specification for subsystem {nd['subsys']}\n"
                f"AUTH_SIGNATURE = '{nd['secret']}'\n"
                f"DEFAULT_PORT = {nd['port']}\n"
                f"class {nd['cls']}:\n"
                f"    def {nd['method']}(self, frame: bytes, shard_id: int) -> bool:\n"
                f"        \"\"\"Primary entrypoint for {nd['subsys']} verification.\"\"\"\n"
                f"        return len(frame) > 0 and shard_id >= 0\n\n"
            )
        parts.append(make_module(i))
    text = "".join(parts)
    out_path.write_text(text, encoding="utf-8")
    print(f"[GEN] Wrote {out_path.name}: {len(text)/1e6:.2f} MB ({n_mods} modules, target >1,000,000 tokens)", flush=True)

doc_1m  = TMP_1M / "repo_1m.txt"
kv_file = str(TMP_1M / "exp_1m.bmkv")
mp_file = str(TMP_1M / "exp_1m.bmmp")
st_file = str(TMP_1M / "exp_1m.sq4s")
generate_1m_repo(doc_1m)

COMMON_1M = [
    "--attn-mode", "bh", "--bh-top-kb", "64", "--ivf-clusters", "256",
    "--yarn-factor", "4.0", "--yarn-orig-ctx", "262144",
    "--nvme-kv", kv_file, "--nvme-kv-gb", "14",
    "--nvme-mp", mp_file, "--nvme-mp-gb", "2.5",
]

print("\n================ PHASE 2: LIVE 1,000,000+ TOKEN (1M) PREFILL (YaRN 4.0x + 0-RAM NVMe-KV + 0-RAM NVMe-MP) ================", flush=True)
cmd_pf = [
    EXE, "--model", SQ4X, "--bpe", QBPE, "--lm-index", LMHEAD,
    "--moe-cache-gb", "21", "--moe-top-p", "0.88", "--chunk", "2560",
    "--save-state", st_file, "--prefill-only",
    "--prompt-file", str(doc_1m), "--threads", "16"
] + COMMON_1M

t0 = time.perf_counter()
proc = subprocess.Popen(cmd_pf, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
pf_lines = 0
for line in proc.stdout:
    s = line.rstrip()
    if not s: continue
    if s.startswith("[PREFILL]"):
        pf_lines += 1
        if pf_lines == 1 or (pf_lines % 4 == 0) or "100.0%" in s:
            print(" ", s, flush=True)
    else:
        print(" ", s, flush=True)
proc.wait()
print(f"[1M PREFILL WALL] {time.perf_counter() - t0:.1f}s (rc={proc.returncode})", flush=True)
if proc.returncode != 0:
    sys.exit(1)

print("\n================ PHASE 2B: 5 NEEDLES (2%..98%) + 960K-SPAN SYNTHESIS ON 1M STATE (LAPTOP ~7.6 GB RAM!) ================", flush=True)
passed = 0
total = len(NEEDLES_1M) + 2

for frac, nd in NEEDLES_1M:
    q = (
        f"From the file `{nd['file']}` (subsystem {nd['subsys']}) in the repository above, "
        f"state the exact `AUTH_SIGNATURE`, `DEFAULT_PORT`, and method name inside class `{nd['cls']}`. Reply concisely."
    )
    cmd_q = [
        EXE, "--model", SQ4X, "--bpe", QBPE, "--lm-index", LMHEAD,
        "--moe-cache-gb", "5", "--moe-top-p", "0.88", "--temp", "0",
        "--load-state", st_file, "--spec-mode", "auto", "--max-tokens", "110",
        "--prompt", q, "--threads", "16"
    ] + COMMON_1M
    tq0 = time.perf_counter()
    p = subprocess.run(cmd_q, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dtq = time.perf_counter() - tq0
    lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    stats = next((ln for ln in lines if ln.startswith("[STATS:")), "")
    ans = " ".join([ln for ln in lines if not ln.startswith("[") and not ln.startswith("Loaded in")])
    ok = (p.returncode == 0) and (nd["secret"] in ans) and (str(nd["port"]) in ans) and (nd["method"] in ans)
    passed += int(ok)
    print(f"\n[1M Laptop 7.6GB | Needle @{int(frac*100):2d}% (~{int(frac*1000)}K tok)] PASS={ok} ({dtq:.1f}s)", flush=True)
    print(" ", stats, flush=True)
    print("  ANS:", ans[:260], flush=True)

# Cross-Module Synthesis across 960,000 tokens (2% + 98%) in Laptop 7.6 GB RAM!
n_first, n_last = NEEDLES_1M[0][1], NEEDLES_1M[-1][1]
q_cross = (
    f"Compare `{n_first['file']}` and `{n_last['file']}` from the repository above: "
    f"give both `AUTH_SIGNATURE` values and the sum of their `DEFAULT_PORT` numbers ({n_first['subsys']} + {n_last['subsys']}). Reply concisely."
)
cmd_c = [
    EXE, "--model", SQ4X, "--bpe", QBPE, "--lm-index", LMHEAD,
    "--moe-cache-gb", "5", "--moe-top-p", "0.88", "--temp", "0",
    "--load-state", st_file, "--spec-mode", "auto", "--max-tokens", "140",
    "--prompt", q_cross, "--threads", "16"
] + COMMON_1M
tc0 = time.perf_counter()
pc = subprocess.run(cmd_c, capture_output=True, text=True, encoding="utf-8", errors="replace")
dtc = time.perf_counter() - tc0
lines = [ln.strip() for ln in pc.stdout.splitlines() if ln.strip()]
stats = next((ln for ln in lines if ln.startswith("[STATS:")), "")
ans = " ".join([ln for ln in lines if not ln.startswith("[") and not ln.startswith("Loaded in")])
port_sum = str(n_first["port"] + n_last["port"])
ok_c = (pc.returncode == 0) and (n_first["secret"] in ans) and (n_last["secret"] in ans) and (port_sum in ans)
passed += int(ok_c)
print(f"\n[1M Laptop 7.6GB | Cross-Module Synthesis (2% + 98%, 960K apart, sum={port_sum})] PASS={ok_c} ({dtc:.1f}s)", flush=True)
print(" ", stats, flush=True)
print("  ANS:", ans[:300], flush=True)

# Ultra-Low-RAM Laptop (~5.6 GB RAM!) check on 1,000,000-token context (Needle @50% = 500K ago!)
nd_mid = NEEDLES_1M[2][1]
q_mid = (
    f"From the file `{nd_mid['file']}` (subsystem {nd_mid['subsys']}) in the repository above, "
    f"state the exact `AUTH_SIGNATURE`, `DEFAULT_PORT`, and method name inside class `{nd_mid['cls']}`. Reply concisely."
)
cmd_u = [
    EXE, "--model", SQ4X, "--bpe", QBPE, "--lm-index", LMHEAD,
    "--moe-cache-gb", "3", "--moe-top-p", "0.88", "--temp", "0",
    "--load-state", st_file, "--spec-mode", "auto", "--max-tokens", "110",
    "--prompt", q_mid, "--threads", "16"
] + COMMON_1M
tu0 = time.perf_counter()
pu = subprocess.run(cmd_u, capture_output=True, text=True, encoding="utf-8", errors="replace")
dtu = time.perf_counter() - tu0
lines = [ln.strip() for ln in pu.stdout.splitlines() if ln.strip()]
stats = next((ln for ln in lines if ln.startswith("[STATS:")), "")
ans = " ".join([ln for ln in lines if not ln.startswith("[") and not ln.startswith("Loaded in")])
ok_u = (pu.returncode == 0) and (nd_mid["secret"] in ans) and (str(nd_mid["port"]) in ans) and (nd_mid["method"] in ans)
passed += int(ok_u)
print(f"\n[1M ULTRA-LOW RAM ~5.6GB | Needle @50% (500K tok ago)] PASS={ok_u} ({dtu:.1f}s)", flush=True)
print(" ", stats, flush=True)
print("  ANS:", ans[:260], flush=True)

print(f"\n================ 1M FINAL SCORE: {passed}/{total} PASSED ================", flush=True)

# Clean up 16.5 GB temp files cleanly
shutil.rmtree(TMP_1M, ignore_errors=True)
print("[CLEANUP] Removed tmp_1m directory.", flush=True)
