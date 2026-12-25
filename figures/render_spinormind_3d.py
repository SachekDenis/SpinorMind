"""
SpinorMind 3D Cinematic Loop Renderer (PyTorch CUDA RTX 4080 + FFmpeg H.264).
Renders a seamless 10-second (600-frame, 1920x1080 @ 60fps) 3D volumetric visualization of:
  1. Central SU(2) Hopf Fibration Spinor Sphere (18 intertwined golden/cyan S^3 -> R^3 fibers)
  2. Internal Lyapunov Free-Energy Equilibrium Core (monotonic inward spiral geodesics)
  3. Orbiting UV Near-Field Ring + 12 Astrophysical Barnes-Hut NoPE Semantic Clusters (2,400 nodes)
  4. Expanding Spherical Coherence Wavefront igniting resonant clusters & curved 3D resonance arcs
  5. Multi-scale GPU Gaussian Bloom, depth-of-field bokeh, ACES Filmic tone mapping, and crisp SVG HUD.
"""
import math, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

W, H = 1920, 1080
FPS = 60
DURATION_S = 10
N_FRAMES = FPS * DURATION_S  # 600 frames, strictly periodic in phi in [0, 2*pi)

OUT_DIR = r"i:\ClaudeProjects\CorobochkaAlgo\SpinorMind\media"
HUD_SVG = os.path.join(OUT_DIR, "_hud_overlay.svg")
HUD_PNG = os.path.join(OUT_DIR, "_hud_overlay.png")
OUT_MP4 = os.path.join(OUT_DIR, "spinormind_3d_loop.mp4")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_gaussian_kernel_1d(sigma: float, radius: int, dev):
    x = torch.arange(-radius, radius + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return k

def separable_blur(img_chw: torch.Tensor, k1d: torch.Tensor) -> torch.Tensor:
    # img_chw: [1, 3, H, W]
    r = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    kv = k1d.view(1, 1, -1, 1).repeat(3, 1, 1, 1)
    out = F.conv2d(img_chw, kh, padding=(0, r), groups=3)
    out = F.conv2d(out, kv, padding=(r, 0), groups=3)
    return out

def generate_hud_overlay():
    os.makedirs(OUT_DIR, exist_ok=True)
    # Crisp transparent-background SVG overlay for Apple-Keynote-grade typography
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="accentGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="50%" stop-color="#818CF8"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <filter id="txtShadow" x="-10%" y="-10%" width="120%" height="120%">
      <feDropShadow dx="0" dy="2" stdDeviation="6" flood-color="#020617" flood-opacity="0.85"/>
    </filter>
  </defs>
  <!-- Top-left clean title lockup -->
  <g filter="url(#txtShadow)">
    <rect x="64" y="54" width="4" height="62" rx="2" fill="url(#accentGrad)"/>
    <text x="84" y="84" font-family="Inter, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="30" font-weight="800" letter-spacing="4.5" fill="#F8FAFC">SPINORMIND</text>
    <text x="84" y="112" font-family="Inter, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="16" font-weight="500" letter-spacing="0.6" fill="#94A3B8">Spinor Fields Are All Attention Needed</text>
  </g>
  <!-- Top-right subtle equation watermark -->
  <g filter="url(#txtShadow)">
    <text x="{W-64}" y="78" text-anchor="end" font-family="'JetBrains Mono', Consolas, monospace" font-size="14" font-weight="600" fill="#7DD3FC" fill-opacity="0.88">Ψₜ = (I − βₜ kₜkₜ†) exp(i ωₜ·σ) Ψₜ₋₁ + βₜ vₜkₜ†</text>
    <text x="{W-64}" y="102" text-anchor="end" font-family="'JetBrains Mono', Consolas, monospace" font-size="12.5" font-weight="500" fill="#94A3B8" fill-opacity="0.80">SU(2) Unitary Precession · Barnes–Hut Field · Lyapunov Equilibrium</text>
  </g>
  <!-- Bottom-left physical legend pills -->
  <g filter="url(#txtShadow)">
    <rect x="64" y="{H-90}" width="176" height="34" rx="17" fill="#0F172A" fill-opacity="0.58" stroke="#F59E0B" stroke-opacity="0.55" stroke-width="1.2"/>
    <circle cx="84" cy="{H-73}" r="4.5" fill="#FBBF24"/>
    <text x="98" y="{H-68}" font-family="Inter, 'Segoe UI', sans-serif" font-size="13" font-weight="600" fill="#FEF3C7">SU(2) Hopf Core</text>

    <rect x="252" y="{H-90}" width="218" height="34" rx="17" fill="#0F172A" fill-opacity="0.58" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1.2"/>
    <circle cx="272" cy="{H-73}" r="4.5" fill="#38BDF8"/>
    <text x="286" y="{H-68}" font-family="Inter, 'Segoe UI', sans-serif" font-size="13" font-weight="600" fill="#E0F2FE">Coherence Wavefront</text>

    <rect x="482" y="{H-90}" width="204" height="34" rx="17" fill="#0F172A" fill-opacity="0.58" stroke="#818CF8" stroke-opacity="0.55" stroke-width="1.2"/>
    <circle cx="502" cy="{H-73}" r="4.5" fill="#A5B4FC"/>
    <text x="516" y="{H-68}" font-family="Inter, 'Segoe UI', sans-serif" font-size="13" font-weight="600" fill="#E0E7FF">Barnes–Hut Field</text>
  </g>
  <!-- Bottom-right minimal repo link -->
  <g filter="url(#txtShadow)">
    <text x="{W-64}" y="{H-67}" text-anchor="end" font-family="'JetBrains Mono', Consolas, monospace" font-size="14.5" font-weight="600" fill="#7DD3FC" fill-opacity="0.92">github.com/SachekDenis/SpinorMind</text>
  </g>
</svg>'''
    with open(HUD_SVG, "w", encoding="utf-8") as f:
        f.write(svg)

    # Render HUD SVG to transparent PNG via headless Edge
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    ud = os.path.join(OUT_DIR, "_edge_hud_prof")
    os.makedirs(ud, exist_ok=True)
    if os.path.exists(HUD_PNG):
        os.remove(HUD_PNG)
    html_wrap = os.path.join(OUT_DIR, "_hud_wrap.html")
    with open(html_wrap, "w", encoding="utf-8") as f:
        f.write(f'<!doctype html><html><body style="margin:0;padding:0;background:transparent;overflow:hidden;">{svg}</body></html>')
    cmd = [
        edge, "--headless=new", "--no-sandbox", "--disable-gpu",
        f"--user-data-dir={ud}",
        "--default-background-color=00000000",
        f"--screenshot={HUD_PNG}",
        f"--window-size={W},{H}",
        "--hide-scrollbars", "--force-device-scale-factor=1",
        f"file:///{html_wrap.replace(os.sep, '/')}"
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    if not os.path.exists(HUD_PNG):
        raise RuntimeError("Failed to render HUD overlay PNG!")

def build_scene_geometry(dev):
    torch.manual_seed(42)

    # 1. SU(2) HOPF FIBRATION (S^3 -> S^2 stereographic projection into R^3!)
    # 22 ultra-dense continuous glowing Hopf fiber ribbons (720 pts/fiber -> liquid smooth!)
    hopf_pts = []
    hopf_cols = []
    hopf_rads = []
    n_fibers = 22
    pts_per_fiber = 720
    t_f = torch.linspace(0, 2 * math.pi, pts_per_fiber + 1, device=dev)[:-1]
    for i in range(n_fibers):
        shell = i % 2
        eta = (0.56 if shell == 0 else 0.94) + 0.06 * math.sin(i * 1.7)
        xi_base = (2 * math.pi * (i // 2)) / (n_fibers // 2) + (0.28 if shell == 1 else 0.0)
        a = math.cos(eta) * torch.cos(t_f + xi_base)
        b = math.cos(eta) * torch.sin(t_f + xi_base)
        c = math.sin(eta) * torch.cos(t_f)
        d = math.sin(eta) * torch.sin(t_f)
        denom = (1.0 - d).clamp(min=0.26)
        pts = torch.stack([a / denom, b / denom, c / denom], dim=-1)
        r_norm = pts.norm(dim=-1, keepdim=True)
        pts = pts * (1.28 / (1.0 + 0.42 * r_norm))
        hopf_pts.append(pts)
        g = 0.5 + 0.5 * torch.sin(t_f * 2.0 + i)
        if shell == 0:
            col = torch.stack([1.40 * torch.ones_like(g), 0.78 + 0.34 * g, 0.14 + 0.18 * g], dim=-1)
            rad = torch.full((pts.shape[0],), 0.018, device=dev)
        else:
            col = torch.stack([0.12 + 0.24 * g, 0.85 + 0.35 * g, 1.45 * torch.ones_like(g)], dim=-1)
            rad = torch.full((pts.shape[0],), 0.016, device=dev)
        hopf_cols.append(col)
        hopf_rads.append(rad)
    hopf_pts = torch.cat(hopf_pts, dim=0)
    hopf_cols = torch.cat(hopf_cols, dim=0)
    hopf_rads = torch.cat(hopf_rads, dim=0)

    # 2. INNER LYAPUNOV FREE-ENERGY CORE PARTICLES (520 luminous particles spiraling inward)
    n_lyap = 520
    lyap_u = torch.rand(n_lyap, device=dev)
    lyap_az = torch.rand(n_lyap, device=dev) * 2 * math.pi
    lyap_el = (torch.rand(n_lyap, device=dev) - 0.5) * 1.05

    # 3. UV LOCAL RING (continuous luminous ring + 16 bright local UV token nodes!)
    n_uv_ring = 480
    uv_ring_ang = torch.linspace(0, 2 * math.pi, n_uv_ring + 1, device=dev)[:-1]
    n_uv = 16
    uv_ang = torch.linspace(0, 2 * math.pi, n_uv + 1, device=dev)[:-1]

    # 4. 12 ASTROPHYSICAL BARNES-HUT NoPE SEMANTIC CLUSTERS (framed cleanly inside 16:9 safe area!)
    n_cl = 12
    nodes_per_cl = 180
    cl_centers = []
    cl_nodes = []
    cl_ids = []
    resonant_set = {1, 5, 9}
    for c in range(n_cl):
        frac = c / float(n_cl)
        ang = frac * 2.0 * math.pi + 0.30
        rad_c = 2.45 + 1.15 * (0.5 + 0.5 * math.sin(frac * 4.0 * math.pi))
        yc = 0.55 * math.sin(frac * 2.0 * math.pi * 2.0 + 0.5)
        center = torch.tensor([rad_c * math.cos(ang), yc, rad_c * math.sin(ang)], device=dev)
        cl_centers.append(center)
        tang = torch.tensor([-math.sin(ang), 0.10 * math.cos(ang * 2.0), math.cos(ang)], device=dev)
        tang = tang / tang.norm()
        u_spread = torch.randn(nodes_per_cl, 1, device=dev) * 0.32
        iso_spread = torch.randn(nodes_per_cl, 3, device=dev) * 0.14
        pts = center.unsqueeze(0) + u_spread * tang.unsqueeze(0) + iso_spread
        cl_nodes.append(pts)
        cl_ids.append(torch.full((nodes_per_cl,), c, device=dev, dtype=torch.long))
    cl_centers = torch.stack(cl_centers, dim=0)
    cl_nodes = torch.cat(cl_nodes, dim=0)
    cl_ids = torch.cat(cl_ids, dim=0)
    cl_node_dist = cl_nodes.norm(dim=-1)

    # 5. CONTINUOUS MULTIPOLE SHELL RINGS around each Barnes-Hut cluster (180 pts/ring -> liquid smooth!)
    shell_pts = []
    shell_cl_id = []
    th_r = torch.linspace(0, 2 * math.pi, 181, device=dev)[:-1]
    sr = 0.40
    for c in range(n_cl):
        ctr = cl_centers[c]
        r1 = torch.stack([sr * torch.cos(th_r), torch.zeros_like(th_r), sr * torch.sin(th_r)], dim=-1) + ctr
        r2 = torch.stack([sr * torch.cos(th_r), sr * torch.sin(th_r), torch.zeros_like(th_r)], dim=-1) + ctr
        shell_pts.extend([r1, r2])
        shell_cl_id.append(torch.full((360,), c, device=dev, dtype=torch.long))
    shell_pts = torch.cat(shell_pts, dim=0)
    shell_cl_id = torch.cat(shell_cl_id, dim=0)

    # 6. BACKGROUND DEEP-SPACE FIELD STARS (450 subtle parallax stars)
    st_th = torch.rand(450, device=dev) * 2 * math.pi
    st_ph = torch.acos(2 * torch.rand(450, device=dev) - 1)
    st_r  = 11.0 + torch.rand(450, device=dev) * 7.0
    stars = torch.stack([st_r * torch.sin(st_ph) * torch.cos(st_th),
                         st_r * torch.cos(st_ph),
                         st_r * torch.sin(st_ph) * torch.sin(st_th)], dim=-1)
    star_b = 0.14 + 0.28 * torch.rand(450, device=dev)

    return {
        "hopf_pts": hopf_pts, "hopf_cols": hopf_cols, "hopf_rads": hopf_rads,
        "lyap_u": lyap_u, "lyap_az": lyap_az, "lyap_el": lyap_el,
        "uv_ang": uv_ang, "uv_ring_ang": uv_ring_ang,
        "cl_centers": cl_centers, "cl_nodes": cl_nodes, "cl_ids": cl_ids,
        "cl_node_dist": cl_node_dist, "resonant_idx": [1, 5, 9],
        "shell_pts": shell_pts, "shell_cl_id": shell_cl_id,
        "stars": stars, "star_b": star_b,
    }

def rot_y(pts: torch.Tensor, ang: float) -> torch.Tensor:
    c, s = math.cos(ang), math.sin(ang)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    return torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1)

def rot_x(pts: torch.Tensor, ang: float) -> torch.Tensor:
    c, s = math.cos(ang), math.sin(ang)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    return torch.stack([x, c * y - s * z, s * y + c * z], dim=-1)

def rot_z(pts: torch.Tensor, ang: float) -> torch.Tensor:
    c, s = math.cos(ang), math.sin(ang)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    return torch.stack([c * x - s * y, s * x + c * y, z], dim=-1)

def splat_points_cuda(canvas: torch.Tensor, pts_3d: torch.Tensor, cols: torch.Tensor, sizes: torch.Tensor,
                      cam_pos: torch.Tensor, cam_fwd: torch.Tensor, cam_right: torch.Tensor, cam_up: torch.Tensor,
                      focal: float):
    """Fast vectorized anti-aliased additive 3D point splatting with depth-of-field bokeh on GPU."""
    rel = pts_3d - cam_pos.unsqueeze(0)
    z = (rel * cam_fwd.unsqueeze(0)).sum(dim=-1)
    mask = z > 0.6
    if not mask.any():
        return
    rel = rel[mask]
    z = z[mask]
    c = cols[mask]
    sz = sizes[mask]

    x_cam = (rel * cam_right.unsqueeze(0)).sum(dim=-1)
    y_cam = (rel * cam_up.unsqueeze(0)).sum(dim=-1)

    u = (x_cam / z) * focal + (W * 0.5)
    v = -(y_cam / z) * focal + (H * 0.5)

    # Perspective size + gentle atmospheric depth falloff
    px_r = (sz / z) * focal
    # Keep particles inside screen bounds with margin
    in_b = (u >= 3) & (u < W - 3) & (v >= 3) & (v < H - 3)
    if not in_b.any():
        return
    u = u[in_b]; v = v[in_b]; z = z[in_b]; c = c[in_b]; px_r = px_r[in_b]

    # Depth brightness modulation (closer = crisper & brighter, far = softer)
    depth_att = (6.8 / (z + 1.2)).clamp(0.28, 1.55).unsqueeze(-1)
    c = c * depth_att

    # Smooth circular Gaussian splat (5x5 circular mask -> silky bokeh, ZERO square artifacts!)
    ui = torch.floor(u).long()
    vi = torch.floor(v).long()
    du = u - ui.float()
    dv = v - vi.float()

    sig = px_r.clamp(0.85, 2.5)
    inv_2s2 = 0.5 / (sig * sig)
    norm_e = 1.0 / (1.0 + 0.38 * sig * sig)

    flat = canvas.view(3, H * W)
    for dy in (-2, -1, 0, 1, 2):
        py = (vi + dy).clamp(0, H - 1)
        dy2 = (dy - dv) ** 2
        for dx in (-2, -1, 0, 1, 2):
            if dx * dx + dy * dy > 5:
                continue  # Circular bokeh footprint!
            w = torch.exp(-(dy2 + (dx - du) ** 2) * inv_2s2) * norm_e
            px = (ui + dx).clamp(0, W - 1)
            idx = py * W + px
            for ch in range(3):
                flat[ch].scatter_add_(0, idx, c[:, ch] * w)

def build_background(dev):
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=dev),
        torch.linspace(-W / float(H), W / float(H), W, device=dev),
        indexing="ij"
    )
    r2 = xx * xx + yy * yy
    # Deep cinematic obsidian-indigo cosmos with rich contrast for neon/gold bloom!
    bg = torch.zeros(3, H, W, device=dev)
    neb = torch.exp(-r2 * 1.45)
    outer = torch.exp(-r2 * 0.42)
    bg[0] = 0.005 + 0.012 * outer + 0.022 * neb
    bg[1] = 0.008 + 0.022 * outer + 0.044 * neb
    bg[2] = 0.020 + 0.052 * outer + 0.095 * neb
    vig = (1.0 - 0.34 * r2).clamp(0.35, 1.0)
    return bg * vig.unsqueeze(0), xx, yy

def add_volumetric_spinor_sphere(canvas: torch.Tensor, xx: torch.Tensor, yy: torch.Tensor,
                                 cam_dist: float, focal: float, core_energy: float, wf_r: float, wf_alpha: float):
    """Analytic 3D ray-sphere Fresnel glass shell + incandescent Lyapunov plasma core + volumetric wavefront shell!"""
    # Screen-space radius of central sphere R=1.22 projected at cam_dist
    ndc_scale = (H * 0.5) / focal  # tan(fov_y/2)
    r_screen = torch.sqrt(xx * xx + yy * yy) * ndc_scale * cam_dist

    # 1. Translucent 3D Quantum Glass Sphere (R=1.28) with crisp Fresnel rim + inner golden plasma
    R_core = 1.28
    inside = (r_screen < R_core)
    z_sph = torch.sqrt((R_core * R_core - r_screen * r_screen).clamp(min=0.0))
    cos_th = (z_sph / R_core).clamp(0.0, 1.0)
    fresnel = torch.pow(1.0 - cos_th, 3.2) * inside.float()
    # Soft outer atmospheric halo around sphere
    halo = torch.exp(-((r_screen - R_core).clamp(min=0.0) / 0.55) ** 2) * 0.16
    # Incandescent golden Lyapunov equilibrium plasma at center
    plasma = torch.exp(-(r_screen / 0.52) ** 2) * (0.42 * core_energy)
    # 2. Delicate Volumetric Translucent Wavefront Rim (thin glowing cyan bubble expanding smoothly!)
    wf_rim = torch.exp(-((r_screen - wf_r) / 0.09) ** 2) * (0.16 * wf_alpha)

    canvas[0] += 0.18 * fresnel + 0.08 * halo + 1.15 * plasma + 0.18 * wf_rim
    canvas[1] += 0.55 * fresnel + 0.24 * halo + 0.68 * plasma + 0.72 * wf_rim
    canvas[2] += 1.05 * fresnel + 0.48 * halo + 0.22 * plasma + 1.15 * wf_rim

def aces_tonemap(x: torch.Tensor) -> torch.Tensor:
    # ACES Filmic Tone Mapping for rich optical bloom without harsh highlight clipping
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = (x * (a * x + b)) / (x * (c * x + d) + e)
    y = y.clamp(0.0, 1.0)
    # Gamma 1/2.2 sRGB curve
    return torch.pow(y, 1.0 / 2.2)

def main():
    t_start = time.time()
    print(f"[3D RENDER] Device: {device} | Target: {W}x{H} @ {FPS}fps ({N_FRAMES} frames = {DURATION_S}s seamless loop)")
    generate_hud_overlay()
    print("[3D RENDER] Rendered crisp transparent SVG HUD overlay.")

    G = build_scene_geometry(device)
    bg_base, bg_xx, bg_yy = build_background(device)

    # Prebuild 3-scale bloom kernels (tight halo + medium optical glow + wide cinematic aura)
    k_tight = make_gaussian_kernel_1d(3.5, 11, device)
    k_med   = make_gaussian_kernel_1d(10.0, 29, device)
    k_wide  = make_gaussian_kernel_1d(26.0, 71, device)

    # Start FFmpeg pipe: raw RGB24 -> H.264 + overlay transparent HUD PNG!
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", HUD_PNG,
        "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto[v]",
        "-map", "[v]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        OUT_MP4
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    # Pre-allocated ultra-dense continuous spherical wavefront rings (1080 pts/ring -> zero gaps!)
    wf_th = torch.linspace(0, 2 * math.pi, 1081, device=device)[:-1]
    wf_ph_lat = torch.tensor([-0.38, 0.0, 0.38], device=device)
    wf_unit = []
    for lat in wf_ph_lat:
        cl, sl = math.cos(lat.item()), math.sin(lat.item())
        wf_unit.append(torch.stack([cl * torch.cos(wf_th), torch.full_like(wf_th, sl), cl * torch.sin(wf_th)], dim=-1))
    wf_unit = torch.cat(wf_unit, dim=0)

    # Ultra-dense Bezier samples (520 pts -> liquid-smooth laser filaments!)
    t_arc = torch.linspace(0.0, 1.0, 520, device=device).unsqueeze(-1)

    focal = W * 0.86

    with torch.no_grad():
        for fi in range(N_FRAMES):
            # Strictly periodic phase phi in [0, 2*pi) -> 100% seamless loop!
            phi = (2.0 * math.pi * fi) / N_FRAMES

            # Smooth 3D orbital camera (framed cleanly inside 16:9 HUD safe area!)
            cam_az = 0.26 * math.sin(phi) + 0.08 * math.sin(2.0 * phi)
            cam_el = 0.42 + 0.08 * math.cos(phi)
            cam_dist = 8.95 + 0.25 * math.sin(phi)
            cam_pos = torch.tensor([
                cam_dist * math.cos(cam_el) * math.sin(cam_az),
                cam_dist * math.sin(cam_el),
                cam_dist * math.cos(cam_el) * math.cos(cam_az)
            ], device=device)
            target = torch.tensor([0.0, 0.0, 0.0], device=device)
            cam_fwd = target - cam_pos
            cam_fwd = cam_fwd / cam_fwd.norm()
            world_up = torch.tensor([0.0, 1.0, 0.0], device=device)
            cam_right = torch.linalg.cross(cam_fwd, world_up)
            cam_right = cam_right / cam_right.norm()
            cam_up = torch.linalg.cross(cam_right, cam_fwd)

            canvas = bg_base.clone()
            core_energy = 1.0 + 0.35 * (0.5 - 0.5 * math.cos(phi)) ** 2
            wf_phase = ((fi / float(N_FRAMES)) * 2.0) % 1.0
            wf_r = 1.32 + wf_phase * 2.95
            wf_alpha = math.sin(wf_phase * math.pi) ** 1.15

            # Volumetric Fresnel 3D Glass Sphere + Lyapunov Plasma Core + Wavefront Bubble!
            add_volumetric_spinor_sphere(canvas, bg_xx, bg_yy, cam_dist, focal, core_energy, wf_r, wf_alpha)

            # A. Deep-space background stars
            star_pts = rot_y(G["stars"], 0.05 * math.sin(phi))
            star_cols = G["star_b"].unsqueeze(-1) * torch.tensor([[0.65, 0.82, 1.20]], device=device)
            splat_points_cuda(canvas, star_pts, star_cols, torch.full((star_pts.shape[0],), 0.024, device=device),
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # B. Central SU(2) Hopf Spinor Ribbons (continuous liquid light!)
            hp = rot_x(rot_y(G["hopf_pts"], phi), 0.22 * math.sin(phi))
            hp = rot_z(hp, 0.14 * math.cos(phi))
            splat_points_cuda(canvas, hp, G["hopf_cols"] * (0.28 * core_energy), G["hopf_rads"],
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # C. Inner Lyapunov Free-Energy Spiral Particles
            s_lyap = (G["lyap_u"] + (fi / float(N_FRAMES)) * 2.0) % 1.0
            r_lyap = 0.90 * torch.pow(1.0 - s_lyap, 1.45) + 0.05
            ang_lyap = G["lyap_az"] + s_lyap * 4.0 * math.pi + phi
            lyap_pts = torch.stack([
                r_lyap * torch.cos(G["lyap_el"]) * torch.cos(ang_lyap),
                r_lyap * torch.sin(G["lyap_el"]) * (1.0 - 0.65 * s_lyap),
                r_lyap * torch.cos(G["lyap_el"]) * torch.sin(ang_lyap),
            ], dim=-1)
            fade_lyap = torch.sin(s_lyap * math.pi)
            lyap_cols = fade_lyap.unsqueeze(-1) * torch.stack([
                1.55 * torch.ones_like(s_lyap),
                0.85 + 0.45 * s_lyap,
                0.22 + 0.55 * s_lyap,
            ], dim=-1)
            splat_points_cuda(canvas, lyap_pts, lyap_cols * 0.55, torch.full((lyap_pts.shape[0],), 0.022, device=device),
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # D. Continuous UV Near-Field Local Ring + 16 luminous UV tokens!
            uv_ra = G["uv_ring_ang"] + phi
            uv_rpts = rot_x(torch.stack([1.78 * torch.cos(uv_ra), 0.06 * torch.sin(uv_ra * 2.0 + phi), 1.78 * torch.sin(uv_ra)], dim=-1), 0.16)
            splat_points_cuda(canvas, uv_rpts, torch.tensor([[0.18, 0.82, 0.78]], device=device).repeat(uv_rpts.shape[0], 1) * 0.20,
                              torch.full((uv_rpts.shape[0],), 0.014, device=device), cam_pos, cam_fwd, cam_right, cam_up, focal)
            uv_a = G["uv_ang"] + phi
            uv_pts = rot_x(torch.stack([1.78 * torch.cos(uv_a), 0.06 * torch.sin(uv_a * 2.0 + phi), 1.78 * torch.sin(uv_a)], dim=-1), 0.16)
            splat_points_cuda(canvas, uv_pts, torch.tensor([[0.45, 1.45, 1.35]], device=device).repeat(uv_pts.shape[0], 1),
                              torch.full((uv_pts.shape[0],), 0.036, device=device), cam_pos, cam_fwd, cam_right, cam_up, focal)

            # E. Continuous Expanding Spherical Coherence Wavefront Rings!
            wf_pts = rot_y(wf_unit * wf_r, 0.5 * phi)
            wf_cols = torch.tensor([[0.22, 0.92, 1.50]], device=device).repeat(wf_pts.shape[0], 1) * (0.16 * wf_alpha)
            splat_points_cuda(canvas, wf_pts, wf_cols, torch.full((wf_pts.shape[0],), 0.015, device=device),
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # F. 12 Astrophysical Barnes-Hut NoPE Semantic Clusters
            gal_ang = 0.14 * math.sin(phi)
            cl_nodes_r = rot_x(rot_y(G["cl_nodes"], gal_ang), 0.12)
            cl_ctrs_r  = rot_x(rot_y(G["cl_centers"], gal_ang), 0.12)
            shell_r    = rot_x(rot_y(G["shell_pts"], gal_ang), 0.12)

            wave_hit = torch.exp(-((G["cl_node_dist"] - wf_r) / 0.42) ** 2) * wf_alpha
            is_res_node = (G["cl_ids"] == 1) | (G["cl_ids"] == 5) | (G["cl_ids"] == 9)
            res_glow = (0.50 + 1.05 * wave_hit + 0.35 * (0.5 - 0.5 * math.cos(2.0 * phi))) * is_res_node.float()

            base_col = torch.tensor([[0.20, 0.32, 0.78]], device=device)
            hit_col  = torch.tensor([[0.30, 1.05, 1.55]], device=device)
            gold_col = torch.tensor([[1.65, 1.00, 0.30]], device=device)

            node_cols = base_col * (0.52 + 0.45 * wave_hit.unsqueeze(-1)) \
                      + hit_col * (res_glow.unsqueeze(-1) * 0.78) \
                      + gold_col * ((res_glow ** 2).unsqueeze(-1) * 0.55)
            node_sz = 0.022 + 0.018 * res_glow
            splat_points_cuda(canvas, cl_nodes_r, node_cols, node_sz,
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # Continuous Multipole Shells around clusters!
            is_res_sh = (G["shell_cl_id"] == 1) | (G["shell_cl_id"] == 5) | (G["shell_cl_id"] == 9)
            sh_cols = torch.where(
                is_res_sh.unsqueeze(-1),
                torch.tensor([[0.32, 0.96, 1.45]], device=device) * (0.16 + 0.18 * wf_alpha),
                torch.tensor([[0.22, 0.32, 0.75]], device=device) * 0.065
            )
            splat_points_cuda(canvas, shell_r, sh_cols, torch.full((shell_r.shape[0],), 0.013, device=device),
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # G. Continuous Luminous 3D Geodesic Resonance Beams (resonant clusters -> Spinor Core!)
            arc_pts_all, arc_cols_all, arc_sz_all = [], [], []
            for ri, cid in enumerate(G["resonant_idx"]):
                p0 = cl_ctrs_r[cid]
                p2 = torch.zeros(3, device=device)
                p1 = 0.5 * p0 + torch.tensor([0.0, 1.15 + 0.22 * math.sin(phi + ri), 0.0], device=device)
                omt = 1.0 - t_arc
                pts_a = (omt ** 2) * p0.unsqueeze(0) + 2.0 * omt * t_arc * p1.unsqueeze(0) + (t_arc ** 2) * p2.unsqueeze(0)
                pulse_pos = ((fi / float(N_FRAMES)) * 2.0 + ri * 0.333) % 1.0
                dist_p = torch.minimum(torch.abs(t_arc.squeeze(-1) - pulse_pos), 1.0 - torch.abs(t_arc.squeeze(-1) - pulse_pos))
                packet = torch.exp(-(dist_p / 0.085) ** 2)
                beam_i = 0.14 + 0.95 * packet
                col_a = beam_i.unsqueeze(-1) * (
                    torch.tensor([[0.28, 0.95, 1.50]], device=device) * (1.0 - t_arc)
                  + torch.tensor([[1.65, 1.05, 0.35]], device=device) * t_arc
                )
                sz_a = 0.014 + 0.024 * packet
                arc_pts_all.append(pts_a); arc_cols_all.append(col_a); arc_sz_all.append(sz_a)
            splat_points_cuda(canvas, torch.cat(arc_pts_all, 0), torch.cat(arc_cols_all, 0), torch.cat(arc_sz_all, 0),
                              cam_pos, cam_fwd, cam_right, cam_up, focal)

            # H. Rich 3-Scale Cinema Optical Bloom + ACES Filmic Tone Mapping!
            c4 = canvas.unsqueeze(0)
            bright = F.relu(c4 - 0.18)
            b1 = separable_blur(bright, k_tight)
            b_half = F.avg_pool2d(bright, 2)
            b2 = F.interpolate(separable_blur(b_half, k_med), size=(H, W), mode="bilinear", align_corners=False)
            b_qtr = F.avg_pool2d(b_half, 2)
            b3 = F.interpolate(separable_blur(b_qtr, k_wide), size=(H, W), mode="bilinear", align_corners=False)

            final_lin = c4 + 0.85 * b1 + 0.72 * b2 + 0.55 * b3
            final_srgb = aces_tonemap(final_lin[0])
            rgb_u8 = (final_srgb.permute(1, 2, 0).mul(255.0).clamp(0, 255).to(torch.uint8)).cpu().numpy()
            proc.stdin.write(rgb_u8.tobytes())

            if (fi + 1) % 100 == 0 or fi == 0:
                el = time.time() - t_start
                print(f"  [FRAME {fi+1:3d}/{N_FRAMES}] {(fi+1)/max(el,1e-3):.1f} render fps | elapsed={el:.1f}s", flush=True)

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        print("FFMPEG ERROR:", err[-1500:])
        sys.exit(1)

    # Clean up temporary HUD files
    for tmpf in (HUD_SVG, HUD_PNG, os.path.join(OUT_DIR, "_hud_wrap.html")):
        if os.path.exists(tmpf): os.remove(tmpf)
    import shutil
    shutil.rmtree(os.path.join(OUT_DIR, "_edge_hud_prof"), ignore_errors=True)

    sz_mb = os.path.getsize(OUT_MP4) / (1024.0 * 1024.0)
    print(f"[DONE] Saved seamless 10s 1080p60 3D loop: {OUT_MP4} ({sz_mb:.2f} MB) in {time.time()-t_start:.1f}s!")

if __name__ == "__main__":
    main()
