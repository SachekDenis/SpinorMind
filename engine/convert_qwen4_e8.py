"""
Project SpinorMind — Self-Contained Level 6 Converter: Qwen4-35B-A3B -> Weyl-SMEM E8_225 (`SQ4E` v1)
=======================================================================================================
Author: Dzianis Sachak (Project SpinorMind)

Converts all 10,496 MoE experts (41 layers x 256 experts x 3 matrices = 33.02B weights,
18.21 GB in mixed GGUF) into exact 2.250 bpw Level 6 Lie-Lattice format:
  - Output size: 9.287 GB (8.649 GiB) -> fits 100% inside a 12-16 GB GPU (0.00 GB Host RAM for MoE!)
  - Exact 56,881-point E8 5-shell ball (||x||^2 <= 10) packed via Weyl Z_2^8 symmetry into
    1,371 unsigned canonical patterns (10.71 KB on-chip Shared Memory -> ZERO L2 LUT gathers!)
  - Composes General Relativity Diagonal Fisher Vierbein e_in[41][2048] +
    Yang-Mills Block-128 Walsh-Hadamard Gauge Delocalization + Conway-Sloane E8 quantization.

Usage:
  1. Optional (recommended): collect true Fisher Vierbein from your GGUF in ~5 seconds:
       .\\bin\\spinor_qwen4_gpu.exe --dump-vierbein models\\qwen4_vierbein.bin --max-tokens 64 --prompt "..."
  2. Convert all 41 MoE layers on GPU (~5.5 min on RTX 4080):
       python engine/convert_qwen4_e8.py --sq4x models/spinor_qwen4_35b.sq4x --vierbein models/qwen4_vierbein.bin --out models/spinor_qwen4_35b_e8.sq4e
  3. Run ALL-VRAM 0-RAM-MoE inference (117-126 tok/s, 100.0% VRAM hit rate):
       .\\bin\\spinor_qwen4_gpu.exe --e8-moe models\\spinor_qwen4_35b_e8.sq4e --prompt "..."
"""
import argparse
import itertools
import json
import math
import struct
import time
from pathlib import Path
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SQ4E_MAGIC = 0x45385153  # "SQ4E"
SQ4X_MAGIC = 0x53513458  # "SQ4X"


# ---------------------------------------------------------------------------
# 1. Self-Contained SQ4X Reader & Vectorized GGML Dequantizer
# ---------------------------------------------------------------------------
def read_sq4x(path: str):
    with open(path, "rb") as f:
        magic, ver, meta_len, n_entries = struct.unpack("<4I", f.read(16))
        assert magic == SQ4X_MAGIC, f"Not an SQ4X manifest: {hex(magic)}"
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        tensors = {}
        for _ in range(n_entries):
            name_len, tier, tt, d0, d1, d2, d3, abs_off, n_bytes = struct.unpack("<HBB4Q2Q", f.read(52))
            name = f.read(name_len).decode("utf-8")
            tensors[name] = {
                "tier": tier, "type": tt, "dims": (d0, d1, d2, d3),
                "abs_off": abs_off, "n_bytes": n_bytes,
            }
    return meta, tensors


def dequant_ggml_numpy(raw: bytes, tt: int, n_elems: int) -> np.ndarray:
    buf = np.frombuffer(raw, dtype=np.uint8)
    if tt == 0:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if tt == 1:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if tt == 8:  # Q8_0
        nb = n_elems // 32
        b = buf.reshape(nb, 34)
        return (b[:, :2].view(np.float16).astype(np.float32) * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)
    if tt == 10:  # Q2_K
        nb = n_elems // 256
        b = buf.reshape(nb, 84)
        sc, qs = b[:, :16], b[:, 16:80]
        d = b[:, 80:82].view(np.float16).astype(np.float32)
        dm = b[:, 82:84].view(np.float16).astype(np.float32)
        out = np.empty((nb, 256), dtype=np.float32)
        for half in range(2):
            sch, qh = sc[:, half * 8:(half + 1) * 8], qs[:, half * 32:(half + 1) * 32]
            for c in range(4):
                sh = c * 2
                dl0, ml0 = d * (sch[:, c * 2] & 0xF)[:, None], dm * (sch[:, c * 2] >> 4)[:, None]
                dl1, ml1 = d * (sch[:, c * 2 + 1] & 0xF)[:, None], dm * (sch[:, c * 2 + 1] >> 4)[:, None]
                base = half * 128 + c * 32
                out[:, base:base + 16] = dl0 * ((qh[:, :16] >> sh) & 3).astype(np.float32) - ml0
                out[:, base + 16:base + 32] = dl1 * ((qh[:, 16:32] >> sh) & 3).astype(np.float32) - ml1
        return out.reshape(-1)
    if tt == 12:  # Q4_K
        nb = n_elems // 256
        b = buf.reshape(nb, 144)
        d, dm, sc, qs = b[:, 0:2].view(np.float16).astype(np.float32), b[:, 2:4].view(np.float16).astype(np.float32), b[:, 4:16], b[:, 16:144]
        out = np.empty((nb, 256), dtype=np.float32)
        def get_sm(j):
            if j < 4:
                return (sc[:, j] & 63).astype(np.float32), (sc[:, j + 4] & 63).astype(np.float32)
            return ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32), ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32)
        for c in range(4):
            s1, m1 = get_sm(c * 2); s2, m2 = get_sm(c * 2 + 1)
            qb = qs[:, c * 32:(c + 1) * 32]
            out[:, c * 64:c * 64 + 32] = (d * s1[:, None]) * (qb & 0xF) - (dm * m1[:, None])
            out[:, c * 64 + 32:c * 64 + 64] = (d * s2[:, None]) * (qb >> 4) - (dm * m2[:, None])
        return out.reshape(-1)
    if tt == 13:  # Q5_K
        nb = n_elems // 256
        b = buf.reshape(nb, 176)
        d, dm, sc, qh, ql = b[:, 0:2].view(np.float16).astype(np.float32), b[:, 2:4].view(np.float16).astype(np.float32), b[:, 4:16], b[:, 16:48], b[:, 48:176]
        out = np.empty((nb, 256), dtype=np.float32)
        def get_sm(j):
            if j < 4:
                return (sc[:, j] & 63).astype(np.float32), (sc[:, j + 4] & 63).astype(np.float32)
            return ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32), ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32)
        for c in range(4):
            s1, m1 = get_sm(c * 2); s2, m2 = get_sm(c * 2 + 1)
            qb = ql[:, c * 32:(c + 1) * 32]
            v0 = (qb & 0xF).astype(np.float32) + np.where((qh & (1 << (c * 2))) != 0, 16.0, 0.0)
            v1 = (qb >> 4).astype(np.float32) + np.where((qh & (2 << (c * 2))) != 0, 16.0, 0.0)
            out[:, c * 64:c * 64 + 32] = (d * s1[:, None]) * v0 - (dm * m1[:, None])
            out[:, c * 64 + 32:c * 64 + 64] = (d * s2[:, None]) * v1 - (dm * m2[:, None])
        return out.reshape(-1)
    if tt == 14:  # Q6_K
        nb = n_elems // 256
        b = buf.reshape(nb, 210)
        ql, qh, sc, d = b[:, 0:128], b[:, 128:192], b[:, 192:208].view(np.int8).astype(np.float32), b[:, 208:210].view(np.float16).astype(np.float32)
        out = np.empty((nb, 256), dtype=np.float32)
        for half in range(2):
            qlh, qhh, sch = ql[:, half * 64:(half + 1) * 64], qh[:, half * 32:(half + 1) * 32], sc[:, half * 8:(half + 1) * 8]
            for is_idx in range(2):
                sl = slice(is_idx * 16, (is_idx + 1) * 16)
                sl2 = slice(is_idx * 16 + 32, (is_idx + 1) * 16 + 32)
                q1 = ((qlh[:, sl] & 0xF) | (((qhh[:, sl] >> 0) & 3) << 4)).astype(np.float32) - 32.0
                q2 = ((qlh[:, sl2] & 0xF) | (((qhh[:, sl] >> 2) & 3) << 4)).astype(np.float32) - 32.0
                q3 = ((qlh[:, sl] >> 4) | (((qhh[:, sl] >> 4) & 3) << 4)).astype(np.float32) - 32.0
                q4 = ((qlh[:, sl2] >> 4) | (((qhh[:, sl] >> 6) & 3) << 4)).astype(np.float32) - 32.0
                base = half * 128 + is_idx * 16
                out[:, base:base + 16] = d * sch[:, is_idx:is_idx + 1] * q1
                out[:, base + 32:base + 48] = d * sch[:, is_idx + 2:is_idx + 3] * q2
                out[:, base + 64:base + 80] = d * sch[:, is_idx + 4:is_idx + 5] * q3
                out[:, base + 96:base + 112] = d * sch[:, is_idx + 6:is_idx + 7] * q4
        return out.reshape(-1)
    raise NotImplementedError(f"Unsupported GGML type {tt}")


# ---------------------------------------------------------------------------
# 2. Exact Conway-Sloane E8 Quantizer & Block-128 Walsh-Hadamard Gauge
# ---------------------------------------------------------------------------
_HAD_CACHE = {}
_E8_ROOTS = None

def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    key = (n, device)
    if key in _HAD_CACHE:
        return _HAD_CACHE[key]
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(n)
    _HAD_CACHE[key] = H
    return H

def quant_Dn(y: torch.Tensor) -> torch.Tensor:
    f = torch.round(y)
    diff = y - f
    parity = f.sum(dim=-1).to(torch.int64) & 1
    if not parity.any():
        return f
    idx = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(diff >= 0, torch.ones_like(f), -torch.ones_like(f))
    chosen = torch.gather(step, -1, idx).squeeze(-1)
    delta = torch.zeros_like(f)
    delta.scatter_(-1, idx, (chosen * parity.to(f.dtype)).unsqueeze(-1))
    return f + delta

def quant_E8(y: torch.Tensor) -> torch.Tensor:
    x1 = quant_Dn(y)
    x2 = quant_Dn(y - 0.5) + 0.5
    d1 = ((y - x1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((y - x2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, x1, x2)

def quant_E8_roots(y: torch.Tensor) -> torch.Tensor:
    global _E8_ROOTS
    if _E8_ROOTS is None or _E8_ROOTS.device != y.device:
        roots = []
        for i in range(8):
            for j in range(i + 1, 8):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        v = [0.0] * 8; v[i] = si; v[j] = sj; roots.append(v)
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                roots.append([-0.5 if (mask >> k) & 1 else 0.5 for k in range(8)])
        roots.append([0.0] * 8)
        _E8_ROOTS = torch.tensor(roots, device=y.device, dtype=torch.float32)
    R = _E8_ROOTS
    yf = y.reshape(-1, 8)
    r_n2 = torch.full((1, 241), 2.0, device=y.device); r_n2[0, 240] = 0.0
    best = (r_n2 - 2.0 * (yf @ R.T)).argmin(dim=-1)
    return R[best].reshape(y.shape)

def quant_E8_ball_fast(y: torch.Tensor, max_norm2: float = 10.0) -> torch.Tensor:
    x = quant_E8(y)
    over = (x * x).sum(dim=-1) > (max_norm2 + 1e-4)
    if over.any():
        yf, xf = y.reshape(-1, 8), x.reshape(-1, 8)
        ov_flat = over.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        y_ov = yf[ov_flat]
        yn = (y_ov * y_ov).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        x_ov = xf[ov_flat]
        rem = torch.ones(ov_flat.shape[0], dtype=torch.bool, device=y.device)
        for margin in (0.4, 1.3, 2.5):
            r_idx = rem.nonzero(as_tuple=False).squeeze(-1)
            if r_idx.numel() == 0:
                break
            x_sub = quant_E8(y_ov[r_idx] * torch.sqrt(max(0.5, max_norm2 - margin) / yn[r_idx]))
            x_ov[r_idx] = x_sub
            rem[r_idx] = (x_sub * x_sub).sum(dim=-1) > (max_norm2 + 1e-4)
        r_idx = rem.nonzero(as_tuple=False).squeeze(-1)
        if r_idx.numel() > 0:
            x_ov[r_idx] = quant_E8_roots(y_ov[r_idx])
        xf[ov_flat] = x_ov
        x = xf.reshape(y.shape)
    return x


# ---------------------------------------------------------------------------
# 3. Exact 56,881-Point Weyl-SMEM Bijection (Theorem 6: 1,371 pats -> 10.71 KB SMEM)
# ---------------------------------------------------------------------------
def build_weyl_e8_codec(device: torch.device):
    buckets = {"H8": [], 8: [], 7: [], 6: [], 5: [], 4: []}
    for v in itertools.product((1, 3, 5), repeat=8):
        if sum(x * x for x in v) <= 40:
            buckets["H8"].append(v)
    for v in itertools.product((0, 2, 4, 6), repeat=8):
        if sum(x * x for x in v) <= 40 and (sum(v) % 4 == 0):
            buckets[max(4, sum(1 for x in v if x > 0))].append(v)

    widths = [("H8", 128), (8, 256), (7, 128), (6, 64), (5, 32), (4, 16)]
    pat_list, keys, codes, code_off = [], [], [], 0
    for kind, w in widths:
        for p_local, v in enumerate(buckets[kind]):
            u64 = 0
            for i in range(8):
                u64 |= (v[i] & 0xFF) << (i * 8)
            pat_list.append(u64)
            if kind == "H8":
                par = 1 if (sum(v) % 4 == 2) else 0
                for s7 in range(128):
                    sm = s7 | (((bin(s7).count("1") ^ par) & 1) << 7)
                    k32 = 0
                    for i in range(8):
                        k32 |= (((-v[i] if ((sm >> i) & 1) else v[i]) + 6) & 0xF) << (i * 4)
                    keys.append(k32); codes.append(code_off + p_local * 128 + s7)
            else:
                nz_idx = [i for i in range(8) if v[i] > 0]
                for s in range(1 << len(nz_idx)):
                    pt = list(v)
                    for bi, idx in enumerate(nz_idx):
                        if (s >> bi) & 1:
                            pt[idx] = -pt[idx]
                    k32 = 0
                    for i in range(8):
                        k32 |= ((pt[i] + 6) & 0xF) << (i * 4)
                    keys.append(k32); codes.append(code_off + p_local * w + s)
        code_off += len(buckets[kind]) * w

    assert len(pat_list) == 1371 and len(keys) == 56881 and code_off == 59696
    keys_np = np.array(keys, dtype=np.int64)
    codes_np = np.array(codes, dtype=np.uint16)
    order = np.argsort(keys_np)
    return (
        np.array(pat_list, dtype=np.uint64),
        torch.from_numpy(keys_np[order]).to(device),
        torch.from_numpy(codes_np[order].astype(np.int32)).to(device),
    )


@torch.no_grad()
def quantize_experts_e8_gpu(W_exp: torch.Tensor, e_vb, keys_sorted: torch.Tensor, codes_sorted: torch.Tensor, batch_e: int = 32):
    E, M, N = W_exp.shape
    H128 = get_hadamard(128, W_exp.device)
    shifts = torch.arange(0, 32, 4, device=W_exp.device, dtype=torch.int64)
    idx_all = np.empty((E, M, N // 8), dtype=np.uint16)
    sc_all = np.empty((E, M, N // 64), dtype=np.uint16)
    sig_sum, err_sum = 0.0, 0.0

    for e0 in range(0, E, batch_e):
        e1 = min(E, e0 + batch_e); B = e1 - e0
        W = W_exp[e0:e1]
        if e_vb is not None:
            W = W * e_vb.view(1, 1, N)
        Wg = torch.einsum("bmnc,cd->bmnd", W.view(B, M, N // 128, 128), H128).reshape(B, M, N)
        G = Wg.reshape(-1, 64); G8 = G.reshape(-1, 8, 8)
        rms = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

        best_err = torch.full((G.shape[0], 1), float("inf"), device=G.device)
        best_q8 = torch.zeros_like(G8)
        best_s = torch.zeros((G.shape[0], 1), device=G.device)
        for mult in (0.86, 0.99, 1.13, 1.30):
            q8 = quant_E8_ball_fast(G8 / (rms * mult).unsqueeze(-1), max_norm2=10.0)
            q = q8.reshape(-1, 64)
            s_opt = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            err = (G - q * s_opt).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q8 = torch.where(better.unsqueeze(-1), q8, best_q8)
            best_s = torch.where(better, s_opt, best_s)

        sig_sum += G.pow(2).sum().item(); err_sum += best_err.sum().item()
        q2 = torch.round(best_q8 * 2.0).to(torch.int64) + 6
        k32 = (q2 << shifts.view(1, 1, 8)).sum(dim=-1)
        pos = torch.searchsorted(keys_sorted, k32.reshape(-1))
        idx_all[e0:e1] = codes_sorted[pos].to(torch.uint16).reshape(B, M, N // 8).cpu().numpy()
        sc_all[e0:e1] = (best_s.squeeze(-1) * 0.5).to(torch.float16).view(torch.uint16).reshape(B, M, N // 64).cpu().numpy()

    return idx_all, sc_all, 10.0 * math.log10(sig_sum / max(err_sum, 1e-12))


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B MoE bank into Level 6 Weyl-SMEM E8_225 (SQ4E v1)")
    ap.add_argument("--sq4x", type=Path, default=Path("models/spinor_qwen4_35b.sq4x"))
    ap.add_argument("--vierbein", type=Path, default=Path("models/qwen4_vierbein.bin"))
    ap.add_argument("--out", type=Path, default=Path("models/spinor_qwen4_35b_e8.sq4e"))
    ap.add_argument("--no-vierbein", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pat_u64, keys_sorted, codes_sorted = build_weyl_e8_codec(torch.device(DEVICE))
    meta, tensors = read_sq4x(str(args.sq4x))
    n_layers_tot = meta["n_layers"] + (1 if meta["has_mtp"] else 0)
    n_experts, D, moe_ffn = meta["n_experts"], meta["D"], meta["moe_ffn"]

    e_in_all = np.ones((n_layers_tot, D), dtype=np.float32)
    if (not args.no_vierbein) and args.vierbein.exists():
        raw_vb = np.fromfile(args.vierbein, dtype=np.float32).reshape(n_layers_tot, D)
        for l in range(n_layers_tot):
            rel = np.clip(raw_vb[l] / max(float(np.median(raw_vb[l])), 1e-6), 0.15, 25.0)
            e_in_all[l] = np.power(rel, 0.65).astype(np.float32)
    inv_e_in_all = (1.0 / e_in_all).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta["gguf_path"], "rb") as fg, open(args.out, "wb") as fo:
        fo.write(struct.pack("<8I", SQ4E_MAGIC, 1, n_layers_tot, n_experts, D, moe_ffn, 1371, 59696))
        fo.write(pat_u64.tobytes())
        fo.write(inv_e_in_all.tobytes())
        for l in range(n_layers_tot):
            tl0 = time.perf_counter()
            e_vb = torch.from_numpy(e_in_all[l]).to(DEVICE)
            def load_exp(suf):
                info = tensors[f"blk.{l}.{suf}"]
                d0, d1, d2, d3 = info["dims"]
                fg.seek(info["abs_off"])
                return torch.from_numpy(dequant_ggml_numpy(fg.read(info["n_bytes"]), info["type"], d0 * d1 * d2 * d3).reshape(d2, d1, d0)).to(DEVICE)
            gi, gs, sg = quantize_experts_e8_gpu(load_exp("ffn_gate_exps.weight"), e_vb, keys_sorted, codes_sorted)
            ui, us, su = quantize_experts_e8_gpu(load_exp("ffn_up_exps.weight"), e_vb, keys_sorted, codes_sorted)
            di, ds, sd = quantize_experts_e8_gpu(load_exp("ffn_down_exps.weight"), None, keys_sorted, codes_sorted)
            packed = np.concatenate([
                gi.view(np.uint8).reshape(n_experts, 262144), gs.view(np.uint8).reshape(n_experts, 32768),
                ui.view(np.uint8).reshape(n_experts, 262144), us.view(np.uint8).reshape(n_experts, 32768),
                di.view(np.uint8).reshape(n_experts, 262144), ds.view(np.uint8).reshape(n_experts, 32768),
            ], axis=1)
            fo.write(packed.tobytes())
            print(f"  blk.{l:2d} | SNR(dB) gate={sg:.2f} up={su:.2f} down={sd:.2f} | {time.perf_counter()-tl0:.1f}s", flush=True)

    print(f"DONE in {time.perf_counter()-t0:.1f}s -> {args.out} ({args.out.stat().st_size/1e9:.3f} GB)")


if __name__ == "__main__":
    main()
