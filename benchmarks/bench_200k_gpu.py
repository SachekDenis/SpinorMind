import os, re, shutil, subprocess, time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO_ROOT, "bin", "spinor_qwen4_gpu.exe")
TMP = os.path.join(REPO_ROOT, "tmp_gpu_200k")
os.makedirs(TMP, exist_ok=True)

NEEDLES = [
    (51,  "module_0051", "QGATE-ALPHA-7391-KRON", 8429, "verify_spinor_handshake", "5% (~10K)"),
    (357, "module_0357", "CVAULT-MID-4826-ORION", 9173, "seal_episodic_block",     "35% (~70K)"),
    (693, "module_0693", "SLEDGER-FLUX-2948-VEGA", 6815, "audit_gauge_invariant",  "68% (~138K)"),
    (969, "module_0969", "HBRIDGE-OMEGA-6154-LYRA", 7631, "commit_delta_frame",    "95% (~193K)"),
]
NEEDLE_MAP = {n[0]: n for n in NEEDLES}

repo_path = os.path.join(TMP, "repo_200k.txt")
lines = ["You are auditing a large enterprise Python repository containing 1020 independent microservice modules.\n"]
for i in range(1020):
    if i in NEEDLE_MAP:
        _, mod, secret, port, fn, _ = NEEDLE_MAP[i]
        lines.append(
            f"# === FILE: services/{mod}.py ===\n"
            f"SERVICE_ID = '{mod}'\n"
            f"AUTH_SIGNATURE = '{secret}'\n"
            f"DEFAULT_PORT = {port}\n"
            f"def {fn}(payload: bytes, nonce: int) -> bool:\n"
            f"    \"\"\"Critical production entrypoint for {mod} on port {port}.\"\"\"\n"
            f"    return (len(payload) ^ nonce) % {port} == {i % 97}\n\n"
        )
    else:
        lines.append(
            f"# === FILE: services/module_{i:04d}.py ===\n"
            f"class WorkerNode_{i:04d}:\n"
            f"    TIMEOUT_MS = {150 + (i * 17) % 850}\n"
            f"    RETRY_LIMIT = {2 + (i % 5)}\n"
            f"    REGION = 'zone-{(i % 9) + 1}'\n"
            f"    def process_batch_{i:04d}(self, items):\n"
            f"        total = 0\n"
            f"        for idx, val in enumerate(items):\n"
            f"            total += (val * {3 + (i % 13)} + idx) ^ {i * 7}\n"
            f"        return total & 0xFFFF\n"
            f"    def health_probe_{i:04d}(self) -> dict:\n"
            f"        return {{'node': 'module_{i:04d}', 'ok': True, 'load': {(i * 13) % 100}}}\n\n"
        )
with open(repo_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("".join(lines))
print(f"[GEN] Wrote {repo_path}: {os.path.getsize(repo_path)/1e6:.2f} MB (1020 modules, >200K tokens)", flush=True)

kv_path = os.path.join(TMP, "gpu_200k.nvme_kv")
mp_path = os.path.join(TMP, "gpu_200k.nvme_mp")
st_path = os.path.join(TMP, "gpu_200k.sq4s")

print("\n================ GPU V5 LIVE 200,000+ TOKEN (200K) PREFILL ON RTX 4080 ================", flush=True)
t0 = time.time()
cmd_pf = [
    EXE, "--vram-moe-gb", "10.3", "--threads", "4", "--chunk", "2560",
    "--bh", "--bh-top-kb", "48", "--bh-clusters", "128",
    "--nvme-kv", kv_path, "--nvme-kv-gb", "3.0",
    "--nvme-mp", mp_path, "--nvme-mp-gb", "0.6",
    "--save-state", st_path, "--prefill-only", "--progress",
    "--prompt-file", repo_path
]
p = subprocess.run(cmd_pf, text=True, encoding="utf-8", errors="replace")
print(f"[PREFILL EXIT={p.returncode} | wall={time.time()-t0:.1f}s]", flush=True)
if p.returncode != 0:
    raise SystemExit(p.returncode)

def run_query(label, query, expected, extra_flags):
    cmd = [
        EXE, "--threads", "4", "--max-tokens", "128",
        "--bh", "--bh-top-kb", "48", "--bh-clusters", "128",
        "--nvme-kv", kv_path, "--nvme-kv-gb", "3.0",
        "--nvme-mp", mp_path, "--nvme-mp-gb", "0.6",
        "--load-state", st_path, "--prompt", query
    ] + extra_flags
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = r.stdout + r.stderr
    ok = all(str(e) in out for e in expected)
    m = re.search(r"\[GPU V2 STATS:.*?\]", out)
    stats = m.group(0) if m else ""
    body = out.split("[GPU STATE]")[-1].strip()
    body = re.sub(r"\[GPU V2 STATS:.*", "", body, flags=re.S).strip()
    ans = " | ".join([ln.strip() for ln in body.splitlines()[1:] if ln.strip()])
    print(f"  [{label}] PASS={ok} | {stats}\n    OUT: {ans[:240]}", flush=True)
    return ok

print("\n================ GPU V5 200K MULTI-NEEDLE + CROSS-SYNTHESIS (RTX 4080 Zero-Copy RAM-DMA) ================", flush=True)
passed = 0
total = 0
for idx, mod, secret, port, fn, pos_lbl in NEEDLES:
    total += 1
    q = f"From services/{mod}.py, reply with ONLY its exact AUTH_SIGNATURE, DEFAULT_PORT, and function name."
    if run_query(f"RTX4080-RAM @{pos_lbl}", q, [secret, str(port), fn], ["--vram-moe-gb", "10.3"]):
        passed += 1

total += 1
q_syn = ("Compare services/module_0051.py and services/module_0969.py. "
         "Reply concisely in one line with BOTH exact AUTH_SIGNATURE strings and the exact integer sum of their two DEFAULT_PORT values.")
if run_query("RTX4080-RAM Cross-183K (5%+95%)", q_syn, ["QGATE-ALPHA-7391-KRON", "HBRIDGE-OMEGA-6154-LYRA", "16060"], ["--vram-moe-gb", "10.3"]):
    passed += 1

print("\n================ GPU V5 200K ZERO-RAM NVMe QUERY (~0.35 GB HOST RAM + 13 GB VRAM!) ================", flush=True)
total += 1
q_zr = "From services/module_0693.py, reply with ONLY its exact AUTH_SIGNATURE, DEFAULT_PORT, and function name."
if run_query("RTX4080-ZeroRAM @68% (~138K)", q_zr, ["SLEDGER-FLUX-2948-VEGA", "6815", "audit_gauge_invariant"], ["--no-ram-moe", "--vram-moe-gb", "10.3"]):
    passed += 1

print(f"\n================ GPU V5 200K SUMMARY: {passed}/{total} PASSED ================", flush=True)
shutil.rmtree(TMP, ignore_errors=True)
print(f"[CLEANUP] Removed {TMP}", flush=True)
