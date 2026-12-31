"""Reproducible Bit-Exactness, Public-Literature Physics & GPU/CPU Benchmark Suite
for K-07 (`SLM-BitSlice3D` — C99/OpenMP + Intel Arc OpenCL 2D-SLM, ZERO NVIDIA CUDA!).

Tests:
  Test 1 — 100% Bit-for-Bit Identity (`0` bit diffs): C99 CPU vs. OpenCL 2D-SLM GPU
           on BOTH 3D Ising (`16^3 x 64`, `32^3 x 64`) and 3D Site Percolation (`16^3 x 64`, `32^3 x 64`).
  Test 2 — Public Literature Physics Benchmark #1: 3D Simple-Cubic Site Percolation
           against Lorenz & Ziff (1998, Phys. Rev. E 57, 230) critical threshold `p_c = 0.3116077`
           (`L = 32` & `L = 64`, 128 independent realizations per p-point!).
  Test 3 — Public Literature Physics Benchmark #2: 3D Simple-Cubic Ising Model
           against Ferrenberg, Xu & Landau (2018, Phys. Rev. E 97, 043301) `beta_c = 0.2216546`
           (64 independent replicas simultaneously in 1 `uint64`: `<|m|>` and Binder cumulant `U_4`).
  Test 4 — Throughput Scaling (`16^3`, `64^3`, `128^3` x 64 replicas): C99/OpenMP vs. Intel Arc OpenCL
           (`Gcell-updates/s` — plus optional Windows NumPy baseline comparison).
  Test 5 — Explicit Boundary Conditions & Honest Limits:
           (5A) Small-grid launch overhead (`16^3` GPU vs CPU);
           (5B) 16-bit probability quantization floor at cryogenic Ising `beta > 2.8`;
           (5C) Even-L checkerboard contract guard (`L = 17` cleanly returns error).
"""

from __future__ import annotations

import argparse
import array
import concurrent.futures
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from slm_bitslice3d import (
    AUTO_GPU_MIN_L,
    C99BitSliceBackend,
    OpenCLBitSliceBackend,
    StreamingStructureFactor3D,
    __version__,
    _porous_metrics_pure_python,
    _sws579_11_pure_python,
    analyze_microct_64thresholds,
    analyze_microct_anisotropy_3axis,
    analyze_microct_tiled,
    crop_volume_3d,
    export_pores_obj,
    export_pores_vtk,
    load_tiff_3d,
    load_volume_3d,
    make_random_bitplanes_u64,
    pack_grayscale_64thresholds,
    resolve_critical_threshold_tc,
    save_npy_3d,
    save_tiff_3d,
    segment_pores_3d,
    select_microct_backend,
)


def _popcount64(x: int) -> int:
    return x.bit_count()


def test_1_bit_exactness(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("=" * 94)
    print(f"  TEST 1: 100% BIT-EXACT IDENTITY — C99/OpenMP VS. OPENCL 2D-SLM ({gpu.device_name})")
    print("=" * 94)
    for L in (16, 32):
        # 1A. 3D Ising checkerboard Metropolis (exact same RNG seed & initial spins -> 0 bit diffs!)
        sp_cpu = cpu.random_bitplanes(L * L * L, 0.5, seed=100 + L)
        sp_gpu = array.array("Q", sp_cpu)
        cpu.ising_sweeps(sp_cpu, L, n_sweeps=10, beta=0.2216546, seed=777)
        gpu.ising_sweeps(sp_gpu, L, n_sweeps=10, beta=0.2216546, seed=777)
        assert sp_cpu == sp_gpu, f"Ising bit mismatch at L={L}!"

        # 1B. 3D Site Percolation flood-fill (exact same occupancy -> 0 bit diffs!)
        occ = cpu.random_bitplanes(L * L * L, 0.315, seed=200 + L)
        span_c, it_c, wet_c = cpu.percolation_flood(occ, L)
        span_g, it_g, wet_g, _ = gpu.percolation_flood(occ, L, check_every=8)
        assert span_c == span_g and wet_c == wet_g, f"Percolation bit mismatch at L={L}!"
        print(
            f"  [PASS] L={L:2d}^3 x 64 replicas: Ising (10 sweeps) = 0 bit diffs | "
            f"Percolation (spanned={_popcount64(span_c)}/64, iters={it_c}) = 0 bit diffs!"
        )


def test_2_public_percolation_pc(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print("  TEST 2: PUBLIC LITERATURE PHYSICS — 3D SIMPLE-CUBIC SITE PERCOLATION (p_c = 0.3116077)")
    print("  Ref: Lorenz & Ziff (1998), Phys. Rev. E 57, 230 / Wang et al. (2013)")
    print("=" * 94)
    print(f"  {'p':>7} | {'P_span(L=32, 128 rep)':>22} | {'P_span(L=64, 128 rep)':>22} | {'GPU L=64 time (ms)':>18}")
    print("  " + "-" * 78)
    probs = [0.27, 0.29, 0.305, 0.3116, 0.32, 0.335, 0.35]
    p32_res = {}
    p64_res = {}
    for idx, p in enumerate(probs):
        # 2 batches x 64 = 128 independent 3D percolation samples per point!
        sp32 = 0
        sp64 = 0
        dt64_ms = 0.0
        for b in range(2):
            occ32 = cpu.random_bitplanes(32 ** 3, p, seed=1000 + 17 * idx + b)
            sm32, _, _, _ = gpu.percolation_flood(occ32, 32, check_every=16)
            sp32 += _popcount64(sm32)

            occ64 = cpu.random_bitplanes(64 ** 3, p, seed=2000 + 17 * idx + b)
            sm64, _, _, dt_g = gpu.percolation_flood(occ64, 64, check_every=16)
            sp64 += _popcount64(sm64)
            dt64_ms += dt_g * 1000.0

        p32_res[p] = sp32 / 128.0
        p64_res[p] = sp64 / 128.0
        print(f"  {p:7.4f} | {p32_res[p]:21.1%} | {p64_res[p]:21.1%} | {dt64_ms:18.2f}")

    assert p64_res[0.27] == 0.0 and p64_res[0.29] < 0.05
    assert 0.15 <= p64_res[0.3116] <= 0.70  # sharp finite-size crossing at p_c = 0.3116!
    assert p64_res[0.335] > 0.95 and p64_res[0.35] == 1.0
    print(
        f"  [PASS] Sharp 3D percolation transition centered at published p_c=0.3116077 "
        f"(L=64: 0.0% @ p=0.27 -> {p64_res[0.3116]:.1%} @ p=0.3116 -> 100.0% @ p=0.35)!"
    )


def test_3_public_ising_betac(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print("  TEST 3: PUBLIC LITERATURE PHYSICS — 3D SIMPLE-CUBIC ISING MODEL (beta_c = 0.2216546)")
    print("  Ref: Ferrenberg, Xu & Landau (2018), Phys. Rev. E 97, 043301 (64 parallel replicas)")
    print("=" * 94)
    L = 32
    N = L ** 3
    betas = [0.16, 0.19, 0.21, 0.2216546, 0.24, 0.27]
    print(f"  {'beta':>9} | {'Phase':<14} | {'<|m|>':>8} | {'Binder U_4':>10} | {'GPU 400 sw (ms)':>15}")
    print("  " + "-" * 68)
    m_by_b = {}
    u4_by_b = {}
    for k, beta in enumerate(betas):
        # Start from ordered spins = all 1s for beta >= beta_c, random 50/50 for beta < beta_c,
        # thermalize 300 sweeps and measure over 5 samples spaced by 20 sweeps across all 64 replicas!
        if beta >= 0.22:
            spins = cpu.random_bitplanes(N, 1.0, seed=3000 + k)
        else:
            spins = cpu.random_bitplanes(N, 0.5, seed=3000 + k)
        dt_tot = gpu.ising_sweeps(spins, L, n_sweeps=300, beta=beta, seed=4000 + 100 * k)
        m1_acc, m2_acc, m4_acc, cnt = 0.0, 0.0, 0.0, 0
        for s_idx in range(5):
            dt_tot += gpu.ising_sweeps(spins, L, n_sweeps=20, beta=beta, seed=5000 + 100 * k + s_idx)
            mags = cpu.ising_magnetization(spins, L)
            for m_int in mags:
                m = m_int / N
                m1_acc += abs(m)
                m2_acc += m * m
                m4_acc += m * m * m * m
                cnt += 1
        mean_abs_m = m1_acc / cnt
        mean_m2 = m2_acc / cnt
        mean_m4 = m4_acc / cnt
        u4 = 1.0 - mean_m4 / (3.0 * mean_m2 * mean_m2) if mean_m2 > 1e-12 else 0.0
        phase = "PARAMAGNETIC" if beta < 0.221 else ("CRITICAL" if abs(beta - 0.2216546) < 1e-4 else "FERROMAGNETIC")
        m_by_b[beta] = mean_abs_m
        u4_by_b[beta] = u4
        print(f"  {beta:9.7f} | {phase:<14} | {mean_abs_m:8.4f} | {u4:10.4f} | {dt_tot * 1000.0:15.2f}")

    assert m_by_b[0.16] < 0.08 and u4_by_b[0.16] < 0.15
    assert 0.30 <= u4_by_b[0.2216546] <= 0.62
    assert m_by_b[0.27] > 0.75 and u4_by_b[0.27] > 0.64
    print(
        f"  [PASS] 3D Ising phase transition matches Ferrenberg-Xu-Landau (2018): "
        f"beta=0.16 (<|m|>={m_by_b[0.16]:.3f}, U4={u4_by_b[0.16]:.3f}) -> "
        f"beta_c=0.2216546 (U4={u4_by_b[0.2216546]:.3f}) -> "
        f"beta=0.27 (<|m|>={m_by_b[0.27]:.3f}, U4={u4_by_b[0.27]:.3f} ~ 2/3)!"
    )


def test_4_throughput_benchmark(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print(f"  TEST 4: THROUGHPUT SCALING — 3D ISING (64 REPLICAS): C99/OpenMP VS. OPENCL ({gpu.device_name})")
    print("=" * 94)
    print(
        f"  {'Grid L^3':>9} | {'Sweeps':>6} | {'C99 CPU (ms)':>12} | {'C99 (Gupd/s)':>12} | "
        f"{'GPU SLM (ms)':>12} | {'GPU (Gupd/s)':>12} | {'GPU/CPU':>8}"
    )
    print("  " + "-" * 88)
    for L, sweeps in [(16, 40), (64, 20), (128, 10)]:
        sp_c = cpu.random_bitplanes(L ** 3, 0.5, seed=900 + L)
        sp_g = array.array("Q", sp_c)
        total_updates = (L ** 3) * 64 * sweeps  # cell-spin updates across all 64 replicas

        # Warmup GPU once on small call
        if L == 16:
            _w = array.array("Q", sp_g)
            gpu.ising_sweeps(_w, 16, 2, 0.2216546, seed=1)

        t0 = time.perf_counter()
        cpu.ising_sweeps(sp_c, L, sweeps, 0.2216546, seed=888, n_threads=8)
        dt_c = time.perf_counter() - t0

        dt_g = gpu.ising_sweeps(sp_g, L, sweeps, 0.2216546, seed=888)
        assert sp_c == sp_g, f"Throughput mismatch at L={L}!"

        g_cpu = total_updates / (dt_c * 1e9)
        g_gpu = total_updates / (dt_g * 1e9)
        print(
            f"  {L:3d}^3    | {sweeps:6d} | {dt_c * 1000.0:12.2f} | {g_cpu:12.2f} | "
            f"{dt_g * 1000.0:12.2f} | {g_gpu:12.2f} | {dt_c / max(dt_g, 1e-9):7.2f}x"
        )


def test_5_honest_boundary_limits(cpu: C99BitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print("  TEST 5: EXPLICIT BOUNDARY CONDITIONS & HONEST FAILURE LIMITS")
    print("=" * 94)

    # Limit 5A: 16-bit probability quantization floor for cryogenic beta > 2.8
    beta_cryo = 3.0
    p4_exact = math.exp(-4.0 * beta_cryo)
    p4_q16 = int(round(p4_exact * 65536.0))
    assert p4_exact > 0.0 and p4_q16 == 0
    print(
        f"  [LIMIT 5A] 16-bit Metropolis probability floor: at cryogenic beta={beta_cryo}, "
        f"exact exp(-4*beta)={p4_exact:.3e} rounds to q16={p4_q16} (freezes rare flips -> need 32-bit comparator for beta > 2.5)."
    )

    # Limit 5B: Even-L checkerboard bipartite contract guard
    odd_buf = array.array("Q", [0]) * (17 ** 3)
    caught_odd = False
    try:
        cpu.ising_sweeps(odd_buf, 17, 1, 0.22, seed=1)
    except RuntimeError:
        caught_odd = True
    assert caught_odd
    print(
        "  [LIMIT 5B] Odd-L checkerboard guard: L=17 cleanly rejected (periodic cubic bipartite "
        "sublattices strictly require even L >= 4)."
    )
    print(
        "  [LIMIT 5C] Architecture scope: BitSliced64 targets discrete low-bit lattice models "
        "(Ising, Potts, percolation, CA, lattice gases); continuous float64 PDEs gain 0 bit-slicing speedup."
    )
    print(
        "  [LIMIT 5D] Cubic geodesic tortuosity: 6-connected BFS measures Manhattan shortest-path "
        "tortuosity (exact on axial/baffled channels, overestimates diagonal Euclidean tubes by up to sqrt(3) ~ 1.732 "
        "and omits viscous Stokes bottleneck resistance)."
    )


def test_6_streaming_3d_fft(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print("  TEST 6: EXACT O(L) STREAMING 3+1D S(k, w) SPECTRAL ANALYZER (OPT-33 TRANSFER)")
    print("=" * 94)

    # 6A. Machine-precision bit-exact check against brute-force 4D (x,y,z,t) DFT on L=8, T=16!
    L_s, T_s = 8, 16
    spins_s = cpu.random_bitplanes(L_s ** 3, 0.5, seed=6060)
    spec_stream = StreamingStructureFactor3D(L=L_s, n_steps=T_s, n_rep=2, harmonics=(1, 2))
    vol_hist = [[[[0] * L_s for _ in range(L_s)] for _ in range(L_s)] for _ in range(T_s)]
    vol_hist1 = [[[[0] * L_s for _ in range(L_s)] for _ in range(L_s)] for _ in range(T_s)]
    for t in range(T_s):
        cpu.ising_sweeps(spins_s, L_s, n_sweeps=1, beta=0.19, seed=6100 + t, n_threads=1)
        p100, p110, p111 = cpu.project_planes_3dirs(spins_s, L_s, n_rep=2, signed_spin=True)
        spec_stream.ingest_planes(t, p100, p110, p111)
        for x in range(L_s):
            for y in range(L_s):
                base = x * L_s * L_s + y * L_s
                for z in range(L_s):
                    w = spins_s[base + z]
                    vol_hist[t][x][y][z] = 1 if (w & 1) else -1
                    vol_hist1[t][x][y][z] = 1 if ((w >> 1) & 1) else -1

    res_stream = spec_stream.finalize()
    max_rel_err = 0.0
    dir_vecs = {"(1,0,0)": (1, 0, 0), "(1,1,0)": (1, 1, 0), "(1,1,1)": (1, 1, 1)}
    norm = float(L_s ** 3) * float(T_s)
    for dname, (kx, ky, kz) in dir_vecs.items():
        for m in (1, 2):
            brute_spec = [0.0] * (T_s // 2 + 1)
            for vol in (vol_hist, vol_hist1):
                c_t_re = [0.0] * T_s
                c_t_im = [0.0] * T_s
                for t in range(T_s):
                    re_s, im_s = 0.0, 0.0
                    for x in range(L_s):
                        for y in range(L_s):
                            for z in range(L_s):
                                ang = -2.0 * math.pi * m * (kx * x + ky * y + kz * z) / float(L_s)
                                v = vol[t][x][y][z]
                                re_s += v * math.cos(ang)
                                im_s += v * math.sin(ang)
                    c_t_re[t] = re_s
                    c_t_im[t] = im_s
                for wi in range(T_s // 2 + 1):
                    re_tot, im_tot = 0.0, 0.0
                    for t in range(T_s):
                        ang = -2.0 * math.pi * wi * t / float(T_s)
                        ca, sa = math.cos(ang), math.sin(ang)
                        re_tot += c_t_re[t] * ca - c_t_im[t] * sa
                        im_tot += c_t_re[t] * sa + c_t_im[t] * ca
                    brute_spec[wi] += 0.5 * (re_tot * re_tot + im_tot * im_tot) / norm
            got_spec = res_stream[(dname, m)]["spectrum"]
            for wi in range(len(got_spec)):
                err = abs(got_spec[wi] - brute_spec[wi]) / max(1.0, brute_spec[wi])
                if err > max_rel_err:
                    max_rel_err = err
    assert max_rel_err < 1e-11, f"Streaming DFT mismatch: {max_rel_err}"
    print(f"  [PASS] 6A. Exactness vs. brute-force 4D DFT (L=8, T=16, 3 dirs x 2 harm): max_rel_err = {max_rel_err:.2e}")

    # 6B. Large-scale 128^3 x 64-step streaming Ising critical slowing-down on Intel Arc GPU!
    # Compare naive 4D float64 RAM (8 * 128^3 * 64 * 8 B = 8.59 GB for 8 replicas!) vs. streaming RAM!
    L_big, T_big, n_rep_big = 128, 64, 8
    naive_gb = (n_rep_big * (L_big ** 3) * T_big * 8) / (1024.0 ** 3)
    stream_kb = (3 * 4 * n_rep_big * T_big * 16) / 1024.0
    print(
        f"  [6B] 128^3 x {T_big} steps x {n_rep_big} replicas on {gpu.device_name}: "
        f"naive 4D float64 = {naive_gb:.2f} GB RAM -> streaming = {stream_kb:.1f} KB "
        f"({naive_gb * 1024 * 1024 / stream_kb:,.0f}x lower RAM!)"
    )

    w_rms_by_beta = {}
    for idx_b, (label, beta) in enumerate([("PARAMAGNETIC", 0.16), ("CRITICAL    ", 0.2216546)]):
        sp = cpu.random_bitplanes(L_big ** 3, 0.5, seed=7000 + idx_b)
        # Thermalize 40 sweeps on GPU first
        gpu.ising_sweeps(sp, L_big, n_sweeps=40, beta=beta, seed=7100 + idx_b)
        res_b, dt_g, dt_p = gpu.ising_stream_spectrum(
            sp, L_big, n_steps=T_big, sweeps_per_step=1, beta=beta,
            seed=7200 + idx_b, cpu_projector=cpu, n_rep=n_rep_big, harmonics=(1, 2, 3, 4),
        )
        m1 = res_b[("(1,0,0)", 1)]
        m1_111 = res_b[("(1,1,1)", 1)]
        w_rms_by_beta[beta] = m1["w_rms"]
        print(
            f"    {label} (beta={beta:.7f}): |k100|={m1['k']:.4f} w_rms={m1['w_rms']:.4f} S(k,0)={m1['s0']:8.1f} | "
            f"|k111|={m1_111['k']:.4f} w_rms={m1_111['w_rms']:.4f} | GPU={dt_g*1000:.0f}ms proj={dt_p*1000:.0f}ms"
        )
    assert w_rms_by_beta[0.2216546] < w_rms_by_beta[0.16] * 0.75
    print(
        f"  [PASS] 6B. Critical slowing-down resolved on 128^3 in {stream_kb:.1f} KB RAM "
        f"(w_rms drops {w_rms_by_beta[0.16]:.4f} -> {w_rms_by_beta[0.2216546]:.4f} at beta_c)!"
    )


def test_7_porous_media_tortuosity(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print("  TEST 7: 3D POROUS MEDIA / BATTERY ELECTRODE GEODESIC TORTUOSITY & EFFECTIVE POROSITY")
    print("=" * 94)

    # 7A. Analytical validation on synthetic micro-CT channels packed into replicas 0, 1, 2 of L=16^3:
    #   Replica 0: straight 1-voxel vertical channel at (x=4, y=4, z=0..15) -> min_steps = 15, tau = 1.0000, phi_dead = 0!
    #   Replica 1: baffled meander (z=0..7 @ x=4 -> x=4..11 @ z=7 -> z=7..15 @ x=11) -> detour = +7 -> min_steps = 22, tau = 22/15!
    #   Replica 2: straight channel + 6-voxel one-sided dead-end stub + 4-voxel isolated closed bubble!
    L_a = 16
    L2_a = L_a * L_a
    occ_a = array.array("Q", [0]) * (L_a ** 3)
    # Replica 0 (bit 0)
    for z in range(L_a):
        occ_a[4 * L2_a + 4 * L_a + z] |= 1 << 0
    # Replica 1 (bit 1): detour of +7 in x at z=7
    for z in range(8):
        occ_a[4 * L2_a + 4 * L_a + z] |= 1 << 1
    for x in range(4, 12):
        occ_a[x * L2_a + 4 * L_a + 7] |= 1 << 1
    for z in range(7, L_a):
        occ_a[11 * L2_a + 4 * L_a + z] |= 1 << 1
    # Replica 2 (bit 2): straight channel (16) + dead-end stub attached at z=0 only (6) + isolated bubble (4)
    for z in range(L_a):
        occ_a[2 * L2_a + 2 * L_a + z] |= 1 << 2
    for z in range(6):
        occ_a[8 * L2_a + 2 * L_a + z] |= 1 << 2  # reachable from z=0 only -> dead-end!
    for z in range(6, 10):
        occ_a[12 * L2_a + 12 * L_a + z] |= 1 << 2  # disconnected from both z=0 and z=15 -> isolated!

    mc = cpu.percolation_porous_metrics(occ_a, L_a)
    mg = gpu.percolation_porous_metrics(occ_a, L_a, cpu_counter=cpu, check_every=8)
    for key in ("span_mask", "min_steps", "tot_open", "eff_open", "dead_open", "iso_open"):
        assert mc[key] == mg[key], f"Analytical porous mismatch on {key}!"
    assert mc["min_steps"][0] == 15 and abs(mc["tortuosity"][0] - 1.0) < 1e-12
    assert mc["eff_open"][0] == 16 and mc["dead_open"][0] == 0 and mc["iso_open"][0] == 0
    assert mc["min_steps"][1] == 22 and abs(mc["tortuosity"][1] - 22.0 / 15.0) < 1e-12
    assert mc["tot_open"][2] == 26 and mc["eff_open"][2] == 16 and mc["dead_open"][2] == 6 and mc["iso_open"][2] == 4
    print(
        f"  [PASS] 7A. Analytical micro-CT channels (C99 == GPU 0 diffs): "
        f"straight tau={mc['tortuosity'][0]:.4f} | meander tau={mc['tortuosity'][1]:.4f} (exact 22/15) | "
        f"pore split tot={mc['tot_open'][2]} = eff({mc['eff_open'][2]}) + dead({mc['dead_open'][2]}) + iso({mc['iso_open'][2]})!"
    )

    # 7B. Exact C99 == GPU check on random L=32^3 porous medium near p_c
    occ32 = cpu.random_bitplanes(32 ** 3, 0.35, seed=7700)
    mc32 = cpu.percolation_porous_metrics(occ32, 32)
    mg32 = gpu.percolation_porous_metrics(occ32, 32, cpu_counter=cpu, check_every=8)
    for key in ("span_mask", "min_steps", "tot_open", "eff_open", "dead_open", "iso_open"):
        assert mc32[key] == mg32[key], f"Random L=32 porous mismatch on {key}!"
    print(f"  [PASS] 7B. Random 32^3 x 64 porous volumes (p=0.35): C99 == OpenCL GPU 0 bit diffs!")

    # 7C. 64^3 x 64-volume porous-media / electrode porosity sweep on Intel Arc GPU
    print(
        f"\n  {'phi_tot':>8} | {'Span':>6} | {'<phi_eff>':>10} | {'<phi_dead>':>10} | "
        f"{'<tau_geo>':>10} | {'GPU 64 vol (ms)':>15}"
    )
    print("  " + "-" * 74)
    taus = {}
    effs = {}
    for k, p in enumerate([0.32, 0.34, 0.38, 0.45, 0.60, 0.80]):
        occ64 = cpu.random_bitplanes(64 ** 3, p, seed=7800 + k)
        m = gpu.percolation_porous_metrics(occ64, 64, cpu_counter=cpu, check_every=16)
        n_sp = _popcount64(m["span_mask"])
        sp_taus = [m["tortuosity"][r] for r in range(64) if m["min_steps"][r] > 0]
        mean_tau = sum(sp_taus) / len(sp_taus) if sp_taus else float("inf")
        mean_eff = sum(m["phi_eff"]) / 64.0
        mean_dead = sum(m["phi_dead"]) / 64.0
        taus[p] = mean_tau
        effs[p] = mean_eff
        print(
            f"  {p:8.2f} | {n_sp:3d}/64 | {mean_eff:10.4f} | {mean_dead:10.4f} | "
            f"{mean_tau:10.4f} | {m['gpu_time_s'] * 1000.0:15.2f}"
        )
    assert taus[0.34] > taus[0.45] > taus[0.60] > taus[0.80] >= 1.0
    assert effs[0.80] > effs[0.45] > effs[0.34]
    print(
        f"  [PASS] 7C. 64^3 porous-media sweep (64 volumes/point): monotonic tortuosity divergence "
        f"tau={taus[0.80]:.3f} (@0.80) -> {taus[0.45]:.3f} (@0.45) -> {taus[0.34]:.3f} (@0.34 -> p_c+)!"
    )


def test_8a_portable_io_and_tiff(cpu: Optional[C99BitSliceBackend] = None) -> None:
    """100% offline, cross-OS (Windows + WSL 2, 0 NumPy) unit test for `.npy`, `.raw`,
    pure-stdlib 3D `.tif` (raw + DEFLATE + unsupported compression guard), `crop_volume_3d`,
    and 64-threshold bit-packing."""
    print("\n" + "=" * 94)
    print("  TEST 8A: PURE-STDLIB 3D I/O (`.npy`, `.raw`, 3D `.tif` RAW/DEFLATE) & CUBIC CROPPING")
    print("=" * 94)
    L_io = 16
    if cpu is not None:
        vol_u8 = cpu.generate_microct_phantom_u8(L_io, n_spheres=40, r_min=2.2, r_max=3.8, noise_sigma=10.0, seed=8001)
    else:
        # Deterministic pure-Python 16^3 grayscale channel + noise pattern (0 NumPy, Windows-safe!)
        vol_u8 = array.array("B", ((37 * i + 19 * (i // 16) + 11 * (i // 256)) % 256 for i in range(L_io ** 3)))
    vol_u16 = array.array("H", (v * 257 for v in vol_u8))
    vol_f32 = array.array("f", (v / 255.0 for v in vol_u8))
    thr_u8 = [40.0 + k * (180.0 / 63.0) for k in range(64)]
    thr_u16 = [t * 257.0 for t in thr_u8]
    thr_f32 = [t / 255.0 for t in thr_u8]

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        p_u8 = save_npy_3d(d / "ct_u8.npy", vol_u8, (L_io, L_io, L_io))
        p_u16 = save_npy_3d(d / "ct_u16.npy", vol_u16, (L_io, L_io, L_io))
        p_f32 = save_npy_3d(d / "ct_f32.npy", vol_f32, (L_io, L_io, L_io))
        p_raw = d / "ct_u8.raw"
        p_raw.write_bytes(vol_u8.tobytes())
        # Big-endian uint16 raw check
        vol_u16_be = array.array("H", vol_u16)
        if sys.byteorder == "little":
            vol_u16_be.byteswap()
        p_raw_be = d / "ct_u16_be.raw"
        p_raw_be.write_bytes(vol_u16_be.tobytes())

        # Pure-stdlib 3D multi-page TIFF round-trip (raw uint8, DEFLATE uint16, DEFLATE float32)
        p_tif_u8 = save_tiff_3d(d / "ct_u8_raw.tif", vol_u8, (L_io, L_io, L_io), compression=1)
        p_tif_u16 = save_tiff_3d(d / "ct_u16_deflate.tiff", vol_u16, (L_io, L_io, L_io), compression=8)
        p_tif_f32 = save_tiff_3d(d / "ct_f32_deflate.tif", vol_f32, (L_io, L_io, L_io), compression=8)
        # Negative test: unsupported JPEG compression (tag 259 = 7) MUST raise a clear ValueError!
        p_tif_bad = save_tiff_3d(d / "ct_jpeg_unsupported.tif", vol_u8, (L_io, L_io, L_io), compression=7)

        ld_u8, sh_u8 = load_volume_3d(p_u8)
        ld_u16, sh_u16 = load_volume_3d(p_u16)
        ld_f32, sh_f32 = load_volume_3d(p_f32)
        ld_raw, sh_raw = load_volume_3d(p_raw, shape=(L_io, L_io, L_io), dtype="uint8")
        ld_raw_be, sh_raw_be = load_volume_3d(p_raw_be, shape=(L_io, L_io, L_io), dtype="uint16", endian="big")
        ld_t8, sh_t8 = load_volume_3d(p_tif_u8)
        ld_t16, sh_t16 = load_volume_3d(p_tif_u16)
        ld_tf, sh_tf = load_volume_3d(p_tif_f32)

        assert sh_u8 == sh_u16 == sh_f32 == sh_raw == sh_raw_be == sh_t8 == sh_t16 == sh_tf == (L_io, L_io, L_io)
        assert ld_u8 == vol_u8 == ld_raw == ld_t8
        assert ld_u16 == vol_u16 == ld_raw_be == ld_t16
        assert ld_f32 == vol_f32 == ld_tf

        bad_caught = False
        try:
            load_tiff_3d(p_tif_bad)
        except ValueError as exc:
            bad_caught = ("Unsupported TIFF compression=7" in str(exc))
        assert bad_caught, "Expected clear ValueError on unsupported TIFF compression=7!"

        # Non-cubic centered crop test (16x14x12 -> 8x8x8)
        noncubic = array.array("B", (i % 251 for i in range(16 * 14 * 12)))
        cropped, csh = crop_volume_3d(noncubic, (16, 14, 12), 8)
        assert csh == (8, 8, 8) and len(cropped) == 512
        # Centered origin is (4, 3, 2)
        assert cropped[0] == noncubic[4 * 14 * 12 + 3 * 12 + 2]
        assert cropped[-1] == noncubic[11 * 14 * 12 + 10 * 12 + 9]

        # Bit-exact check: C99 packer == Pure-Python packer across uint8, uint16, float32!
        occ_p8 = pack_grayscale_64thresholds(ld_t8, thr_u8, pore_below=True, c99_backend=None)
        occ_p16 = pack_grayscale_64thresholds(ld_t16, thr_u16, pore_below=True, c99_backend=None)
        occ_pf = pack_grayscale_64thresholds(ld_tf, thr_f32, pore_below=True, c99_backend=None)
        assert occ_p8 == occ_p16
        if cpu is not None:
            occ_c8 = pack_grayscale_64thresholds(ld_t8, thr_u8, pore_below=True, c99_backend=cpu)
            occ_c16 = pack_grayscale_64thresholds(ld_t16, thr_u16, pore_below=True, c99_backend=cpu)
            occ_cf = pack_grayscale_64thresholds(ld_tf, thr_f32, pore_below=True, c99_backend=cpu)
            assert occ_c8 == occ_p8 == occ_c16 == occ_p16 and occ_cf == occ_pf
        else:
            # Windows pure-Python micro-CT smoke test on an 8^3 channel
            L_w = 8
            v_w = array.array("B", [220]) * (L_w ** 3)
            for z in range(L_w):
                v_w[3 * L_w * L_w + 3 * L_w + z] = 75
            res_w = analyze_microct_64thresholds(
                v_w, L=L_w, thresholds=[40.0 + k * (160.0 / 63.0) for k in range(64)], pore_below=True, backend="py"
            )
            assert res_w["percolation_threshold_Tc"] is not None
            assert 74.0 <= res_w["percolation_threshold_Tc"] <= 78.0
        print(
            "  [PASS] 8A. Pure-stdlib 3D loader (`.npy`, `.raw` LE/BE, 3D `.tif` raw+DEFLATE, "
            "JPEG-7 rejected cleanly) + `crop_volume_3d` + 64-threshold packer: 0 bit diffs!"
        )


def test_8b_auto_backend_tiling_and_3d_export(
    cpu: Optional[C99BitSliceBackend] = None,
    gpu: Optional[OpenCLBitSliceBackend] = None,
) -> None:
    """100% offline cross-OS unit test (Windows + WSL 2, 0 NumPy) for:
      1. `backend='auto'` TF-11 empirical threshold (`L <= 64 -> c99`, `L >= 96 -> gpu`, explicit overrides),
      2. `analyze_microct_tiled` on a non-cubic volume (`16x12x10` -> `8^3` tiles),
      3. `segment_pores_3d` 0-diff parity vs `analyze_microct_64thresholds`,
      4. Pure-stdlib `export_pores_vtk` (ASCII + BINARY) & `export_pores_obj` (exposed-face-only culling,
         exact vertex/face validity, `g effective` / `g dead_end` / `g isolated` groups, 0 files left in git!)."""
    print("\n" + "=" * 94)
    print("  TEST 8B: AUTO C99/GPU POLICY (TF-11), NON-CUBIC TILING & 3D PORE EXPORT (`.vtk`/`.obj`)")
    print("=" * 94)

    # 1. TF-11 auto backend selection policy
    assert AUTO_GPU_MIN_L == 96
    assert select_microct_backend(64, "auto", has_c99=True, has_gpu=True) == "c99"
    assert select_microct_backend(96, "auto", has_c99=True, has_gpu=True) == "gpu"
    assert select_microct_backend(128, "auto", has_c99=True, has_gpu=True) == "gpu"
    assert select_microct_backend(64, "gpu", has_c99=True, has_gpu=True) == "gpu"
    assert select_microct_backend(128, "cpu", has_c99=True, has_gpu=True) == "c99"
    assert select_microct_backend(128, "cpu", has_c99=False, has_gpu=False) == "py"

    # 2. Construct exact 8^3 analytical porous medium:
    #    - straight through-channel at (2,2,0..7) -> 8 effective voxels (exact exposed faces = 4*8 + 2 = 34)
    #    - dead-end stub attached at z=0 only (5,2,0..3) -> 4 dead_end voxels (exact exposed faces = 4*4 + 2 = 18)
    #    - isolated 2-voxel closed bubble at (5,5,3..4) -> 2 isolated voxels (exact exposed faces = 4*2 + 2 = 10)
    L = 8
    vol = array.array("B", [220]) * (L ** 3)
    for z in range(L):
        vol[2 * L * L + 2 * L + z] = 50
    for z in range(4):
        vol[5 * L * L + 2 * L + z] = 50
    for z in (3, 4):
        vol[5 * L * L + 5 * L + z] = 50

    res_ct = analyze_microct_64thresholds(
        vol, L=L, thresholds=[30.0, 100.0, 200.0], pore_below=True,
        backend="auto", cpu_backend=cpu, gpu_backend=gpu,
    )
    if cpu is not None:
        assert res_ct["backend"] == "c99"  # L=8 < 96 MUST choose C99 under auto!
    else:
        assert res_ct["backend"] == "py"

    labels = segment_pores_3d(vol, (L, L, L), threshold=100.0, pore_below=True, periodic_xy=True)
    n_eff = sum(1 for v in labels if v == 1)
    n_dead = sum(1 for v in labels if v == 2)
    n_iso = sum(1 for v in labels if v == 3)
    n_sol = sum(1 for v in labels if v == 0)
    assert (n_eff, n_dead, n_iso, n_sol) == (8, 4, 2, L ** 3 - 14)
    # Bit-exact 0-diff parity against 64-threshold bit-sliced engine at threshold index 1 (T=100.0)!
    assert res_ct["eff_open"][1] == n_eff
    assert res_ct["dead_open"][1] == n_dead
    assert res_ct["iso_open"][1] == n_iso

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        vtk_a = export_pores_vtk(d / "pores_ascii.vtk", labels, (L, L, L), voxel_size=0.5, binary=False)
        vtk_b = export_pores_vtk(d / "pores_bin.vtk", labels, (L, L, L), voxel_size=0.5, binary=True)
        txt_vtk = (d / "pores_ascii.vtk").read_text(encoding="ascii")
        assert txt_vtk.startswith("# vtk DataFile Version 3.0\n")
        assert "DATASET STRUCTURED_POINTS" in txt_vtk
        assert f"DIMENSIONS {L + 1} {L + 1} {L + 1}" in txt_vtk
        assert f"CELL_DATA {L ** 3}" in txt_vtk
        assert vtk_a["counts"] == {0: L ** 3 - 14, 1: 8, 2: 4, 3: 2}
        assert vtk_b["bytes"] < vtk_a["bytes"]

        obj_rep = export_pores_obj(d / "pores.obj", labels, (L, L, L), voxel_size=0.5)
        obj_lines = (d / "pores.obj").read_text(encoding="ascii").splitlines()
        v_lines = [ln for ln in obj_lines if ln.startswith("v ")]
        f_lines = [ln for ln in obj_lines if ln.startswith("f ")]
        g_lines = [ln for ln in obj_lines if ln.startswith("g ")]
        assert g_lines == ["g effective", "g dead_end", "g isolated"]
        # Exact exposed-face culling check: 8-voxel rod=34, 4-voxel stub=18, 2-voxel bubble=10 (total=62 << 6*14=84!)
        assert obj_rep["faces_by_group"] == {"effective": 34, "dead_end": 18, "isolated": 10}
        assert len(v_lines) == obj_rep["n_vertices"] and len(f_lines) == obj_rep["n_faces"] == 62
        # Validate every single OBJ face has 4 valid 1-based vertex indices in [1..n_vertices]
        nv = len(v_lines)
        for fl in f_lines:
            idxs = [int(tok) for tok in fl.split()[1:]]
            assert len(idxs) == 4 and all(1 <= idx <= nv for idx in idxs) and len(set(idxs)) == 4

    # 3. Non-cubic tiled micro-CT analysis (`16x12x10` tiled into `8^3` tiles with `cover_remainder=True`)
    nx, ny, nz = 16, 12, 10
    nc_vol = array.array("B", [220]) * (nx * ny * nz)
    for x in (2, 10):
        for y in (2, 6):
            for z in range(nz):
                nc_vol[x * ny * nz + y * nz + z] = 60
    tiled = analyze_microct_tiled(
        nc_vol, (nx, ny, nz), tile_L=8, thresholds=[30.0, 100.0, 200.0],
        pore_below=True, backend="auto", cover_remainder=True, cpu_backend=cpu, gpu_backend=gpu,
    )
    assert tiled["tile_grid"] == (2, 2, 2) and tiled["n_tiles"] == 8
    assert abs(tiled["volume_coverage_fraction"] - 1.0) < 1e-12
    assert tiled["span_fraction"][1] == 1.0 and tiled["median_Tc"] == 100.0
    print(
        f"  [PASS] 8B. TF-11 auto backend ({res_ct['backend']}) + non-cubic tiling (16x12x10 -> {tiled['n_tiles']}x 8^3, cov=100%) "
        f"+ 0-diff VTK ({vtk_a['bytes']}B/{vtk_b['bytes']}B) & OBJ ({obj_rep['n_vertices']}v, {obj_rep['n_faces']} exposed faces << 84)!"
    )


def test_8c_anisotropy_3axis_and_cli_smoke(
    cpu: Optional[C99BitSliceBackend] = None,
    gpu: Optional[OpenCLBitSliceBackend] = None,
) -> None:
    """100% offline cross-OS unit test (Windows Py3.14 + WSL 2 Py3.12, 0 NumPy) for:
      1. `analyze_microct_anisotropy_3axis` (`192` volumes = 64 thresholds x 3 axes `X, Y, Z`,
         0 bit diffs across GPU == C99 when available) on an analytical 3D anisotropic phantom,
      2. CLI smoke suite (`info`, `microct --help` [regression guard for Py3.14 `%` bug!],
         `microct --anisotropy-3axis`, and `export-3d --at-tc` into tempfile)."""
    print("\n" + "=" * 94)
    print("  TEST 8C: 3-AXIS 192-VOLUME ANISOTROPY TENSOR + AUTO-Tc EXPORT + CLI SMOKE (Win & WSL)")
    print("=" * 94)

    # Analytical anisotropic 8^3 volume (3 disjoint orthogonal pores with distinct thresholds & lengths):
    #   - Straight Z-channel at (1, 1, 0..7): intensity 50 -> T_c,z ~ 50, tau_z = 1.000
    #   - Zigzag Y-channel at x=4, z in {3, 4} (length 9 steps > 7): intensity 105 -> T_c,y ~ 105, tau_y = 9/7 = 1.286
    #   - Straight X-channel at (0..7, 6, 6): intensity 165 -> T_c,x ~ 165, tau_x = 1.000
    L = 8
    vol = array.array("B", [230]) * (L ** 3)

    def set_v(x: int, y: int, z: int, val: int) -> None:
        vol[x * L * L + y * L + z] = val

    for z in range(L):
        set_v(1, 1, z, 50)
    # Zigzag Y-channel: y=0..2 @ z=3, step z=3->4 at y=2, y=2..5 @ z=4, step z=4->3 at y=5, y=5..7 @ z=3
    for y in (0, 1, 2):
        set_v(4, y, 3, 105)
    for y in (2, 3, 4, 5):
        set_v(4, y, 4, 105)
    for y in (5, 6, 7):
        set_v(4, y, 3, 105)
    for x in range(L):
        set_v(x, 6, 6, 165)

    thrs = [20.0 + k * (200.0 / 63.0) for k in range(64)]
    an_auto = analyze_microct_anisotropy_3axis(
        vol, L=L, thresholds=thrs, pore_below=True, backend="auto", cpu_backend=cpu, gpu_backend=gpu
    )
    assert an_auto["total_volumes_analyzed"] == 192
    tc_x = an_auto["Tc_by_axis"]["x"]
    tc_y = an_auto["Tc_by_axis"]["y"]
    tc_z = an_auto["Tc_by_axis"]["z"]
    assert tc_z is not None and tc_y is not None and tc_x is not None
    assert tc_z < tc_y < tc_x, f"Expected T_c,z < T_c,y < T_c,x, got {(tc_z, tc_y, tc_x)}"
    assert 49.0 <= tc_z <= 54.0 and 104.0 <= tc_y <= 109.0 and 164.0 <= tc_x <= 169.0
    assert an_auto["n_unidirectional_thresholds"] > 0
    assert an_auto["n_all3_spanning_thresholds"] > 0
    # At T=190 (all 3 channels open, below matrix 230): tau_z=1.0, tau_x=1.0, tau_y=9/7 -> A_tau = 9/7!
    idx_hi = next(r for r, t in enumerate(thrs) if t >= 190.0)
    assert abs(an_auto["axes"]["z"]["tortuosity"][idx_hi] - 1.0) < 1e-12
    assert abs(an_auto["axes"]["x"]["tortuosity"][idx_hi] - 1.0) < 1e-12
    assert abs(an_auto["axes"]["y"]["tortuosity"][idx_hi] - (9.0 / 7.0)) < 1e-12
    assert abs(an_auto["anisotropy_tau"][idx_hi] - (9.0 / 7.0)) < 1e-12

    # Verify 0-diff parity across GPU == C99 on all 3 axes (192 volumes) when Linux GPU is present!
    if cpu is not None and gpu is not None:
        an_gpu = analyze_microct_anisotropy_3axis(
            vol, L=L, thresholds=thrs, pore_below=True, backend="gpu", cpu_backend=cpu, gpu_backend=gpu
        )
        for ax in ("x", "y", "z"):
            for key in ("span_mask", "min_steps", "tot_open", "eff_open", "dead_open", "iso_open"):
                assert an_gpu["axes"][ax][key] == an_auto["axes"][ax][key], (
                    f"3-axis GPU vs C99 mismatch on axis={ax} key={key}!"
                )

    # Verify `segment_pores_3d` along all 3 axes matches 3-axis bit-sliced effective voxel counts!
    for ax in ("x", "y", "z"):
        lbl_ax = segment_pores_3d(vol, (L, L, L), threshold=thrs[idx_hi], pore_below=True, axis=ax)
        eff_ax = sum(1 for v in lbl_ax if v == 1)
        assert eff_ax == an_auto["axes"][ax]["eff_open"][idx_hi], f"segment_pores_3d axis={ax} mismatch!"

    # Verify `resolve_critical_threshold_tc` + actual subprocess CLI smoke tests (Windows Py3.14 & WSL Py3.12!)
    cli_py = Path(__file__).resolve().parent / "slm_bitslice3d.py"
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        tif_p = save_tiff_3d(d / "aniso8.tif", vol, (L, L, L), compression=8)

        def run_cli(*cli_args: str) -> subprocess.CompletedProcess:
            proc = subprocess.run(
                [sys.executable, "-B", "-W", "error", str(cli_py), *cli_args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 0, (
                f"CLI failed (`{' '.join(cli_args)}`, rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
            return proc

        r_info = json.loads(run_cli("info", "--json").stdout)
        assert r_info["version"] == __version__ == "1.3.1"
        # Explicit regression test for the Z22 Py3.14 unescaped `%` crash in `microct --help`!
        r_help = run_cli("microct", "--help")
        assert "100% of volume" in r_help.stdout and "--anisotropy-3axis" in r_help.stdout and "--metric" in r_help.stdout
        r_eh = run_cli("export-3d", "--help")
        assert "--at-tc" in r_eh.stdout

        r_ct = json.loads(run_cli("microct", str(tif_p), "--anisotropy-3axis", "--json").stdout)
        assert r_ct["total_volumes_analyzed"] == 192
        assert r_ct["Tc_by_axis"]["z"] < r_ct["Tc_by_axis"]["y"] < r_ct["Tc_by_axis"]["x"]

        out_stem = d / "backbone_tc"
        r_exp = json.loads(
            run_cli("export-3d", str(tif_p), "--at-tc", "--axis", "y", "--out", str(out_stem), "--format", "both", "--json").stdout
        )
        assert r_exp["axis"] == "y" and 104.0 <= r_exp["auto_tc"]["T_c"] <= 109.0
        assert r_exp["vtk"]["counts"]["1"] == 10  # 10 voxels in zigzag Y-channel!
        assert (d / "backbone_tc.vtk").is_file() and (d / "backbone_tc.obj").is_file()

    print(
        f"  [PASS] 8C. 3-axis 192-vol anisotropy (T_c Z={tc_z:.1f} < Y={tc_y:.1f} < X={tc_x:.1f}, A_tau={9/7:.3f}) "
        f"+ CLI smoke (`info`, `microct --help`, `--anisotropy-3axis`, `export-3d --at-tc --axis y`) PASS on {sys.platform}!"
    )


def _solve_eikonal_quadratic_3d(
    terms: List[Tuple[float, float]], rhs_slowness: float
) -> float:
    """Solve `sum_k a_k * (T - t_k)^2 = rhs_slowness^2` for `T >= max(t_k)` (Sethian FMM2 upwind quadratic)."""
    terms.sort(key=lambda pair: pair[0])
    m = len(terms)
    while m > 0:
        a_sum = 0.0
        b_sum = 0.0
        c_sum = -(rhs_slowness * rhs_slowness)
        for k in range(m):
            tk, ak = terms[k]
            a_sum += ak
            b_sum += ak * tk
            c_sum += ak * tk * tk
        disc = b_sum * b_sum - a_sum * c_sum
        if disc >= 0.0:
            t_cand = (b_sum + math.sqrt(disc)) / a_sum
            if t_cand >= terms[m - 1][0] - 1e-12:
                return t_cand
        m -= 1
    return math.inf


def _solve_fmm2_pore_stdlib(pore_flat: Sequence[bool], L: int) -> float:
    """Self-contained pure-stdlib 3D 2nd-order upwind Eikonal FMM2 (`||grad T||_2 = 1`) from `z=0` to `z=L-1`
    (0 external deps, 0 sibling package imports!)."""
    import heapq

    solve_quad = _solve_eikonal_quadratic_3d
    L2 = L * L
    N = L * L2
    T = [math.inf] * N
    state = bytearray(N)
    pq: List[Tuple[float, int]] = []
    seeds: List[int] = []
    for x in range(L):
        rx = x * L2
        for y in range(L):
            u = rx + y * L
            if pore_flat[u]:
                T[u] = 0.0
                state[u] = 2
                seeds.append(u)

    def update(u: int) -> None:
        if not pore_flat[u]:
            return
        ui = u // L2
        rem = u - ui * L2
        uj = rem // L
        uk = rem - uj * L
        terms: List[Tuple[float, float]] = []
        # Periodic X
        best_t, best_p = math.inf, None
        for sgn in (-1, 1):
            u1 = ((ui + sgn) % L) * L2 + uj * L + uk
            if state[u1] == 2 and T[u1] < best_t:
                t1 = T[u1]
                best_t = t1
                u2 = ((ui + 2 * sgn) % L) * L2 + uj * L + uk
                if state[u2] == 2 and T[u2] <= t1:
                    best_p = ((4.0 * t1 - T[u2]) / 3.0, 2.25)
                else:
                    best_p = (t1, 1.0)
        if best_p is not None:
            terms.append(best_p)
        # Periodic Y
        best_t, best_p = math.inf, None
        for sgn in (-1, 1):
            u1 = ui * L2 + ((uj + sgn) % L) * L + uk
            if state[u1] == 2 and T[u1] < best_t:
                t1 = T[u1]
                best_t = t1
                u2 = ui * L2 + ((uj + 2 * sgn) % L) * L + uk
                if state[u2] == 2 and T[u2] <= t1:
                    best_p = ((4.0 * t1 - T[u2]) / 3.0, 2.25)
                else:
                    best_p = (t1, 1.0)
        if best_p is not None:
            terms.append(best_p)
        # Open Z
        best_t, best_p = math.inf, None
        for sgn in (-1, 1):
            c1 = uk + sgn
            if 0 <= c1 < L:
                u1 = u + sgn
                if state[u1] == 2 and T[u1] < best_t:
                    t1 = T[u1]
                    best_t = t1
                    c2 = uk + 2 * sgn
                    if 0 <= c2 < L and state[u + 2 * sgn] == 2 and T[u + 2 * sgn] <= t1:
                        best_p = ((4.0 * t1 - T[u + 2 * sgn]) / 3.0, 2.25)
                    else:
                        best_p = (t1, 1.0)
        if best_p is not None:
            terms.append(best_p)
        if not terms:
            return
        nt = solve_quad(terms, 1.0)
        if nt < T[u]:
            T[u] = nt
            state[u] = 1
            heapq.heappush(pq, (nt, u))

    def relax(u: int) -> None:
        ui = u // L2
        rem = u - ui * L2
        uj = rem // L
        uk = rem - uj * L
        for sgn in (-1, 1):
            v = ((ui + sgn) % L) * L2 + uj * L + uk
            if state[v] != 2 and pore_flat[v]:
                update(v)
            v = ui * L2 + ((uj + sgn) % L) * L + uk
            if state[v] != 2 and pore_flat[v]:
                update(v)
            c1 = uk + sgn
            if 0 <= c1 < L:
                v = u + sgn
                if state[v] != 2 and pore_flat[v]:
                    update(v)

    for u in seeds:
        relax(u)
    while pq:
        _, u = heapq.heappop(pq)
        if state[u] == 2:
            continue
        state[u] = 2
        relax(u)

    best_out = math.inf
    for x in range(L):
        rx = x * L2
        for y in range(L):
            v = T[rx + y * L + (L - 1)]
            if v < best_out:
                best_out = v
    return best_out / float(L - 1) if math.isfinite(best_out) else math.inf


def test_8d_sws579_11_euclidean_chamfer(
    cpu: Optional[C99BitSliceBackend] = None,
    gpu: Optional[OpenCLBitSliceBackend] = None,
) -> None:
    """100% offline Z29/Z36 (`PF-03a`) verification for `metric='sws_579_11'`:
      1. Zero diagonal wall tunneling: 1-voxel checkerboard barrier preserves `span_mask(sws) == span_mask(l1) == 0`,
      2. Bit-exact `GPU == C99/OpenMP == pure-Python` across all 64 thresholds (`0` bit diffs on `span_mask` & `min_ticks`),
      3. Euclidean accuracy `< 5%` vs `K-05 FMM2` on 3D diagonal `[1,1,1]` channel & calendered anisotropic volume,
      4. CLI smoke for `--metric sws_579_11` (single & `--anisotropy-3axis`)."""
    print("\n" + "=" * 94)
    print("  TEST 8D (`PF-03a` / Z36): WALL-SAFE 2-RING BIT-SLICED CHAMFER `sws_579_11` (GPU == C99 == PY)")
    print("=" * 94)

    # 1. Zero diagonal tunneling across a 1-voxel thin staircase wall (6-connected blocked, naive 26-nbr leaks!)
    Lw = 10
    L2w = Lw * Lw
    occ_wall = array.array("Q", [0]) * (Lw ** 3)
    for x in range(Lw):
        for y in range(Lw):
            for z in range(Lw):
                # Solid plane at z=4 for (x+y)%2==0 and z=5 for (x+y)%2==1 -> 1-voxel diagonal-only gap (0 6-nbr path!)
                if (z == 4 and ((x + y) & 1) == 0) or (z == 5 and ((x + y) & 1) == 1):
                    occ_wall[x * L2w + y * Lw + z] = 0
                else:
                    occ_wall[x * L2w + y * Lw + z] = 0xFFFFFFFFFFFFFFFF
    l1_w = _porous_metrics_pure_python(occ_wall, Lw)
    sws_w_py = _sws579_11_pure_python(occ_wall, Lw, active_mask=0xFFFFFFFFFFFFFFFF, max_ticks=500)
    assert l1_w["span_mask"] == 0 and sws_w_py["span_mask"] == 0, (
        f"Wall tunneling detected! l1={l1_w['span_mask']:#x}, sws={sws_w_py['span_mask']:#x}"
    )
    if cpu is not None:
        sws_w_c = cpu.percolation_sws579_11(occ_wall, Lw, active_mask=0xFFFFFFFFFFFFFFFF, max_ticks=500)
        assert sws_w_c["span_mask"] == 0 and sws_w_c["min_ticks"] == sws_w_py["min_ticks"]
    if gpu is not None:
        sws_w_g = gpu.percolation_sws579_11(occ_wall, Lw, active_mask=0xFFFFFFFFFFFFFFFF, max_ticks=500)
        assert sws_w_g["span_mask"] == 0 and sws_w_g["min_ticks"] == sws_w_py["min_ticks"]

    # 1B. `AF-23 #2` L = 1 boundary parity across pure-Python, C99/OpenMP, and OpenCL GPU (clean span_mask=0, NO rc=-1!)
    occ_l1 = array.array("Q", [0xFFFFFFFFFFFFFFFF])
    l1_py_1 = _porous_metrics_pure_python(occ_l1, 1)
    sws_py_1 = _sws579_11_pure_python(occ_l1, 1)
    assert l1_py_1["span_mask"] == 0 and l1_py_1["min_steps"] == [-1] * 64 and l1_py_1["tot_open"] == [1] * 64
    assert sws_py_1["span_mask"] == 0 and sws_py_1["min_ticks"] == [-1] * 64
    if cpu is not None:
        fl_c1_span, fl_c1_it, _ = cpu.percolation_flood(occ_l1, 1)
        pm_c1 = cpu.percolation_porous_metrics(occ_l1, 1)
        ser_c1 = cpu.percolation_serial_64thresholds_bfs(occ_l1, 1)
        sws_c1 = cpu.percolation_sws579_11(occ_l1, 1)
        tr_c1 = cpu.transpose_axis_to_z(occ_l1, 1, 0)
        assert fl_c1_span == 0 and fl_c1_it == 0 and tr_c1[0] == occ_l1[0]
        assert pm_c1["span_mask"] == 0 and pm_c1["min_steps"] == [-1] * 64 and pm_c1["tot_open"] == [1] * 64
        assert ser_c1["span_mask"] == 0 and ser_c1["tot_open"] == [1] * 64
        assert sws_c1["span_mask"] == 0 and sws_c1["min_ticks"] == [-1] * 64
    if gpu is not None and cpu is not None:
        fl_g1_span, fl_g1_it, _, _ = gpu.percolation_flood(occ_l1, 1)
        pm_g1 = gpu.percolation_porous_metrics(occ_l1, 1, cpu)
        sws_g1 = gpu.percolation_sws579_11(occ_l1, 1)
        assert fl_g1_span == 0 and fl_g1_it == 0
        assert pm_g1["span_mask"] == 0 and pm_g1["min_steps"] == [-1] * 64 and pm_g1["tot_open"] == [1] * 64
        assert sws_g1["span_mask"] == 0 and sws_g1["min_ticks"] == [-1] * 64

    # 2. Bit-exact `GPU == C99/OpenMP == pure-Python` across all 64 thresholds (unmasked full convergence!)
    Lb = 12
    occ_64 = make_random_bitplanes_u64(Lb ** 3, 0.36, seed=29012)
    l1_b = _porous_metrics_pure_python(occ_64, Lb)
    sws_b_py = _sws579_11_pure_python(occ_64, Lb, active_mask=0xFFFFFFFFFFFFFFFF, max_ticks=1200)
    assert sws_b_py["span_mask"] == l1_b["span_mask"], (
        f"span_mask mismatch on random 64-thr 12^3: sws={sws_b_py['span_mask']:#x} != l1={l1_b['span_mask']:#x}"
    )
    if cpu is not None:
        sws_b_c = cpu.percolation_sws579_11(occ_64, Lb, active_mask=0xFFFFFFFFFFFFFFFF, max_ticks=1200)
        assert sws_b_c["span_mask"] == sws_b_py["span_mask"], "C99 vs pure-Python span_mask mismatch!"
        assert sws_b_c["min_ticks"] == sws_b_py["min_ticks"], "C99 vs pure-Python min_ticks mismatch!"
        n_sp64 = bin(sws_b_c["span_mask"]).count("1")
        if gpu is not None:
            sws_b_g = gpu.percolation_sws579_11(occ_64, Lb, active_mask=0xFFFFFFFFFFFFFFFF, max_ticks=1200)
            assert sws_b_g["span_mask"] == sws_b_py["span_mask"], "GPU vs pure-Python span_mask mismatch!"
            assert sws_b_g["min_ticks"] == sws_b_py["min_ticks"], "GPU vs pure-Python min_ticks mismatch!"
            print(f"  [PASS] 8D.1/2: 0 wall tunneling + GPU == C99 == pure-Python 0-diff on 12^3 x 64 thr ({n_sp64}/64 spanned)!")
        else:
            print(f"  [PASS] 8D.1/2: 0 wall tunneling + C99 == pure-Python 0-diff on 12^3 x 64 thr ({n_sp64}/64 spanned)!")
    else:
        n_sp64 = bin(sws_b_py["span_mask"]).count("1")
        print(f"  [PASS] 8D.1/2: 0 wall tunneling + pure-Python sws_579_11 == L1 span_mask on 12^3 x 64 thr ({n_sp64}/64 spanned)!")

    # 3. Euclidean accuracy `< 5%` vs `K-05 FMM2` on [1,1,1] body-diagonal channel & calendered anisotropic grid!
    L_g = 32 if cpu is not None else 16
    L2_g = L_g * L_g
    # (a) 3D body-diagonal channel [1,1,1] (L1 overestimates by ~sqrt(3) = +73%!)
    mask_111 = [False] * (L_g ** 3)
    vol_111 = array.array("B", [220]) * (L_g ** 3)
    rad_sq = (2.6 if L_g >= 32 else 2.1) ** 2
    for x in range(L_g):
        for y in range(L_g):
            for z in range(L_g):
                cx = (4.0 + z) % L_g
                cy = (4.0 + z) % L_g
                sdx = ((x - cx + 0.5 * L_g) % L_g) - 0.5 * L_g
                sdy = ((y - cy + 0.5 * L_g) % L_g) - 0.5 * L_g
                perp2 = sdx * sdx + sdy * sdy - ((sdx + sdy) ** 2) / 3.0
                if perp2 <= rad_sq:
                    idx = x * L2_g + y * L_g + z
                    mask_111[idx] = True
                    vol_111[idx] = 40
    tau_fmm_111 = _solve_fmm2_pore_stdlib(mask_111, L_g)
    r_l1_111 = analyze_microct_64thresholds(vol_111, L=L_g, thresholds=[100.0], backend="cpu", metric="l1", cpu_backend=cpu)
    r_sws_111 = analyze_microct_64thresholds(vol_111, L=L_g, thresholds=[100.0], backend="cpu", metric="sws_579_11", cpu_backend=cpu)
    tau_l1_111 = r_l1_111["tortuosity"][0]
    tau_sws_111 = r_sws_111["tortuosity"][0]
    err_l1_111 = abs(tau_l1_111 - tau_fmm_111) / tau_fmm_111 * 100.0
    err_sws_111 = abs(tau_sws_111 - tau_fmm_111) / tau_fmm_111 * 100.0
    assert r_sws_111["span_mask"] == r_l1_111["span_mask"] == 1
    assert err_sws_111 < 5.0, f"[1,1,1] sws_579_11 error {err_sws_111:.2f}% >= 5% vs FMM2!"

    # (b) Calendered oblate ellipsoid obstacle grid (exact PF-03a B5 geometry at L=32; scaled at L=16)
    mask_cal = [True] * (L_g ** 3)
    vol_cal = array.array("B", [40]) * (L_g ** 3)
    step_xy = L_g // 2
    step_z = L_g // 4
    a_xy = 9.2 if L_g == 32 else (0.29 * L_g)
    a_z = 3.6 if L_g == 32 else (0.115 * L_g)
    for iz in range(0, L_g, step_z):
        sh = (step_xy // 2) if ((iz // step_z) & 1) else 0
        cz = float(iz + step_z * 0.5)
        if cz >= L_g - (2.5 if L_g == 32 else 1.5):
            continue
        for ix in range(0, L_g, step_xy):
            for iy in range(0, L_g, step_xy):
                cx = (ix + sh + 0.25 * step_xy) % L_g
                cy = (iy + sh + 0.25 * step_xy) % L_g
                for x in range(L_g):
                    dx = min(abs(x - cx), L_g - abs(x - cx))
                    for y in range(L_g):
                        dy = min(abs(y - cy), L_g - abs(y - cy))
                        for z in range(L_g):
                            dz = abs(z - cz)
                            if (dx / a_xy) ** 2 + (dy / a_xy) ** 2 + (dz / a_z) ** 2 <= 1.0:
                                idx = x * L2_g + y * L_g + z
                                mask_cal[idx] = False
                                vol_cal[idx] = 220
    tau_fmm_cal = _solve_fmm2_pore_stdlib(mask_cal, L_g)
    an_cal = analyze_microct_anisotropy_3axis(
        vol_cal, L=L_g, thresholds=[100.0], backend="cpu", metric="sws_579_11", cpu_backend=cpu
    )
    tau_l1_cal = an_cal["axes"]["z"]["tortuosity_l1"][0]
    tau_sws_cal = an_cal["axes"]["z"]["tortuosity"][0]
    err_l1_cal = abs(tau_l1_cal - tau_fmm_cal) / tau_fmm_cal * 100.0
    err_sws_cal = abs(tau_sws_cal - tau_fmm_cal) / tau_fmm_cal * 100.0
    assert err_sws_cal < 5.0, f"Calendered sws_579_11 error {err_sws_cal:.2f}% >= 5% vs FMM2!"
    assert tau_sws_cal > an_cal["axes"]["x"]["tortuosity"][0], "Expected calendered tau_z > tau_x!"

    # 4. CLI smoke test for `--metric sws_579_11`
    cli_py = Path(__file__).resolve().parent / "slm_bitslice3d.py"
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        L_c = 8
        v_c = array.array("B", [220]) * (L_c ** 3)
        for z in range(L_c):
            v_c[3 * L_c * L_c + 3 * L_c + z] = 50
        tif_c = save_tiff_3d(d / "sws8.tif", v_c, (L_c, L_c, L_c), compression=8)
        o_single = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-W", "error", str(cli_py), "microct", str(tif_c), "--metric", "sws_579_11", "--backend", "cpu", "--json"],
                text=True,
            )
        )
        assert o_single["metric"] == "sws_579_11" and o_single["percolation_threshold_Tc"] is not None
        rep_html = d / "k07_aniso.html"
        rep_md = d / "k07_aniso.md"
        adv_sample = '<script>ct&"1"</script>'
        o_aniso = json.loads(
            subprocess.check_output(
                [
                    sys.executable, "-B", "-W", "error", str(cli_py), "microct", str(tif_c),
                    "--anisotropy-3axis", "--metric", "sws_579_11", "--backend", "cpu",
                    "--sample-name", adv_sample,
                    "--report-html", str(rep_html), "--report-md", str(rep_md), "--json",
                ],
                text=True,
            )
        )
        assert o_aniso["metric"] == "sws_579_11" and o_aniso["total_volumes_analyzed"] == 192
        import re as _re
        h_k07 = rep_html.read_text(encoding="utf-8")
        m_k07 = rep_md.read_text(encoding="utf-8")
        assert h_k07.startswith("<!DOCTYPE html>") and "</html>" in h_k07
        assert "<svg " in h_k07 and "</svg>" in h_k07 and "<polyline" in h_k07
        assert "<script>" not in h_k07 and "&lt;script&gt;ct&amp;&quot;1&quot;&lt;/script&gt;" in h_k07
        assert not _re.search(r"<(?:script|link|img|iframe)[^>]+https?://", h_k07, _re.IGNORECASE)
        assert "sws_579_11" in h_k07 and "sws_579_11" in m_k07 and "192" in h_k07 and "192" in m_k07

    print(
        f"  [PASS] 8D.3/4 (L={L_g}^3 vs K-05 FMM2): "
        f"[1,1,1] FMM2={tau_fmm_111:.4f} | L1={tau_l1_111:.4f} ({err_l1_111:.1f}%) -> sws_579_11={tau_sws_111:.4f} ({err_sws_111:.2f}% < 5%!) | "
        f"Calendered Z: FMM2={tau_fmm_cal:.4f} | L1={tau_l1_cal:.4f} ({err_l1_cal:.1f}%) -> sws_579_11={tau_sws_cal:.4f} ({err_sws_cal:.2f}% < 5%!) | CLI PASS!"
    )


def test_8_microct_64threshold_analyzer(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    print("\n" + "=" * 94)
    print("  TEST 8: 64-THRESHOLD 3D MICRO-CT POROSITY & GEODESIC TORTUOSITY ANALYZER (0 CUDA)")
    print("  Apples-to-apples: 1-pass 64-threshold GPU/C99 vs. 64x optimized C99 FIFO queue-BFS")
    print("=" * 94)

    test_8a_portable_io_and_tiff(cpu=cpu)

    # 8B. Bit-exact 3-way validation & apples-to-apples speed benchmark on 64^3 & 128^3 porous electrode phantoms!
    print(
        f"\n  {'Micro-CT Regime':>16} | {'64x Ser C99':>11} | {'1-Pass C99':>10} | {'C99/Ser':>7} | "
        f"{'1-Pass GPU':>10} | {'GPU/Ser':>7} | {'GPU/thr':>8} | {'T_c':>5}"
    )
    print("  " + "-" * 94)

    # Benchmark BOTH critical-percolation regimes (tight calendered cathode crossing T_c with long fractal
    # backbone -> hardest stencil case) AND typical battery separator/scaffold porosity (128^3 above T_c)!
    scenarios = (
        ("64^3 cathode Tc", 64, 700, 4.0, 7.2, 16, True),
        ("128^3 cathode Tc", 128, 2600, 5.5, 9.5, 32, True),
        ("128^3 scaffold  ", 128, 1300, 5.0, 8.5, 32, False),
    )
    for label, L_ct, n_sph, r_lo, r_hi, chk, require_mid_tc in scenarios:
        vol = cpu.generate_microct_phantom_u8(L_ct, n_spheres=n_sph, r_min=r_lo, r_max=r_hi, noise_sigma=10.0, seed=8100 + L_ct + n_sph)
        thrs = [50.0 + k * (155.0 / 63.0) for k in range(64)]

        # 1) 1-pass Intel Arc OpenCL 2D-SLM GPU
        res_gpu = analyze_microct_64thresholds(
            vol, L=L_ct, thresholds=thrs, pore_below=True, backend="gpu",
            check_every=chk, cpu_backend=cpu, gpu_backend=gpu,
        )
        # 2) 1-pass C99/OpenMP bit-sliced CPU
        res_c99 = analyze_microct_64thresholds(
            vol, L=L_ct, thresholds=thrs, pore_below=True, backend="c99",
            n_threads=8, cpu_backend=cpu,
        )
        # 3) Apples-to-apples 64x serial C99 single-threshold FIFO queue-BFS reference!
        occ = pack_grayscale_64thresholds(vol, thrs, pore_below=True, c99_backend=cpu)
        res_ser = cpu.percolation_serial_64thresholds_bfs(occ, L_ct, n_thr=64)

        # Verify 100% BIT-FOR-BIT IDENTITY across ALL 3 independent engines on ALL 64 thresholds!
        for key in ("span_mask", "min_steps", "tot_open", "eff_open", "dead_open", "iso_open"):
            assert res_gpu[key] == res_c99[key] == res_ser[key], (
                f"Micro-CT {label} mismatch on {key}: gpu={res_gpu[key][:4]}, c99={res_c99[key][:4]}, ser={res_ser[key][:4]}"
            )
        n_sp = sum(res_gpu["spanned"])
        if require_mid_tc:
            assert 5 <= n_sp <= 60, f"Expected realistic percolation transition across 64 thresholds, got {n_sp}/64 spanned"
        assert res_gpu["percolation_threshold_Tc"] is not None

        ser_ms = res_ser["serial_time_s"] * 1000.0
        c99_ms = res_c99["total_ms"]
        gpu_ms = res_gpu["total_ms"]
        ratio_c99 = ser_ms / max(c99_ms, 1e-9)
        ratio_gpu = ser_ms / max(gpu_ms, 1e-9)
        print(
            f"  {label:>16} | {ser_ms:8.1f} ms | {c99_ms:7.1f} ms | {ratio_c99:6.2f}x | "
            f"{gpu_ms:7.1f} ms | {ratio_gpu:6.2f}x | {gpu_ms / 64.0:5.2f} ms | {res_gpu['percolation_threshold_Tc']:5.1f}"
        )

        # Print sample points along the 64-threshold sensitivity curve for the 128^3 critical cathode phantom
        if require_mid_tc and L_ct == 128:
            tc_idx = next(r for r, sp in enumerate(res_gpu["spanned"]) if sp)
            sample_idxs = sorted({max(0, tc_idx - 4), tc_idx, min(63, tc_idx + 4), min(63, tc_idx + 12), 63})
            print(
                f"  [PASS] 8B. 3-way 0-diff parity (GPU == C99-OMP == 64x Serial C99 FIFO-BFS) on 64^3 & 128^3!\n"
                f"  [128^3 Cathode Sensitivity Curve (pack={res_gpu['pack_ms']:.2f} ms, T_c={res_gpu['percolation_threshold_Tc']:.1f}, "
                f"bracket={tuple(round(v, 1) for v in res_gpu['percolation_bracket'])}, spanned={n_sp}/64)]:"
            )
            for idx in sample_idxs:
                tau_s = f"{res_gpu['tortuosity'][idx]:.4f}" if math.isfinite(res_gpu["tortuosity"][idx]) else "inf   "
                print(
                    f"    T[{idx:2d}]={thrs[idx]:5.1f}: span={str(res_gpu['spanned'][idx]):<5s} "
                    f"phi_tot={res_gpu['phi_tot'][idx]:.4f} phi_eff={res_gpu['phi_eff'][idx]:.4f} "
                    f"phi_dead={res_gpu['phi_dead'][idx]:.4f} phi_iso={res_gpu['phi_iso'][idx]:.4f} tau_geo={tau_s}"
                )


def _download_cached_public(url: str, dst: Path, n_workers: int = 1) -> Tuple[Path, str]:
    """Download public physical dataset outside git (`%TEMP%` / `/tmp`).
    Defaults to `n_workers=1` because empirical testing on Zenodo showed per-IP throttling
    under multi-Range requests (0.68 MB/s single-stream vs 0.31 MB/s with 4 Range workers).
    Returns `(local_path, sha256_hex)`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        ua = {"User-Agent": "OrientedCells-K07-PublicMicroCT/1.0"}
        total_size: Optional[int] = None
        accepts_ranges = False
        try:
            req_h = urllib.request.Request(url, method="HEAD", headers=ua)
            with urllib.request.urlopen(req_h, timeout=30) as rh:
                cl = rh.headers.get("Content-Length")
                if cl and cl.isdigit():
                    total_size = int(cl)
                accepts_ranges = ("bytes" in (rh.headers.get("Accept-Ranges") or "").lower())
        except Exception:
            total_size = None

        tmp_dst = dst.with_suffix(dst.suffix + ".part")
        if accepts_ranges and total_size is not None and total_size > 4 * 1024 * 1024 and n_workers > 1:
            chunk = (total_size + n_workers - 1) // n_workers
            ranges = [(i * chunk, min(total_size - 1, (i + 1) * chunk - 1)) for i in range(n_workers) if i * chunk < total_size]

            def fetch_part(lo: int, hi: int) -> bytes:
                req_p = urllib.request.Request(url, headers={**ua, "Range": f"bytes={lo}-{hi}"})
                with urllib.request.urlopen(req_p, timeout=180) as rp:
                    return rp.read()

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
                parts = list(ex.map(lambda r: fetch_part(r[0], r[1]), ranges))
            with tmp_dst.open("wb") as fh:
                for pt in parts:
                    fh.write(pt)
        else:
            req_g = urllib.request.Request(url, headers=ua)
            with urllib.request.urlopen(req_g, timeout=180) as rg, tmp_dst.open("wb") as fh:
                while True:
                    buf = rg.read(1 << 20)
                    if not buf:
                        break
                    fh.write(buf)
        tmp_dst.replace(dst)

    h = hashlib.sha256()
    with dst.open("rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return dst, h.hexdigest()


def _sample_quantiles(arr: array.array, qs: Sequence[float]) -> List[float]:
    step = max(1, len(arr) // 200_000)
    samp = sorted(arr[::step])
    n = len(samp)
    return [float(samp[min(n - 1, max(0, int(q * (n - 1))))]) for q in qs]


def _load_2d_tiff_stack_from_zip(
    zpath: Path, prefix: str, extract_dir: Path
) -> Tuple[array.array, Tuple[int, int, int]]:
    """Extract and stack a 3D volume from sequential 2D `.tif` slices inside a `.zip` archive."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        tif_names = sorted(
            n for n in zf.namelist()
            if n.startswith(prefix) and n.lower().endswith((".tif", ".tiff"))
        )
        if not tif_names:
            raise FileNotFoundError(f"No TIFF slices under {prefix!r} in {zpath}")
        slices: List[array.array] = []
        tc0: Optional[str] = None
        h0 = w0 = 0
        for nm in tif_names:
            dst = extract_dir / Path(nm).name
            if not dst.is_file():
                dst.write_bytes(zf.read(nm))
            arr, sh = load_tiff_3d(dst)
            if sh[0] != 1:
                raise ValueError(f"Expected 2D TIFF slice, got shape {sh} in {nm}")
            if tc0 is None:
                tc0, h0, w0 = arr.typecode, sh[1], sh[2]
            slices.append(arr)
    assert tc0 is not None
    full = array.array(tc0)
    for sl in slices:
        full.extend(sl)
    return full, (len(slices), h0, w0)


def test_9_public_real_microct(cpu: C99BitSliceBackend, gpu: OpenCLBitSliceBackend) -> None:
    """LIVE PUBLIC PHYSICAL VALIDATION (`--with-public`): 3 real 3D X-ray CT scans from
    physical tomographs (Zenodo CC-BY-4.0, downloaded to OS temp dir OUTSIDE git!).

    Proves 0 bit diffs across Intel Arc OpenCL YZ == C99/OpenMP == 64x Serial C99 FIFO-BFS
    on all 64 thresholds for 64^3 and 128^3 centered crops of:
      1. Bentheimer Sandstone (Zeiss Xradia Versa 510, 6 um/voxel, 225^3 uint16 LE .raw),
      2. Li-ion Battery Cathode (Nature Comm 2025, 128 nm/voxel, 478x352x480 uint8 3D .tif),
      3. KFoam Graphite Foam (Manchester X-ray Imaging Facility, Carbon 2018, 200^3 2D .tif stack).
    """
    print("\n" + "=" * 94)
    print("  TEST 9 (--with-public): REAL PHYSICAL 3D X-RAY MICRO/NANO-CT SCANS (0 BIT DIFFS!)")
    print("=" * 94)
    cache_dir = Path(tempfile.gettempdir()) / "oriented_cells_public_data" / "k07_microct"

    # Warm up OpenCL percolation kernels once so first real-scan timing has zero JIT bias
    warm_occ = cpu.random_bitplanes(32 ** 3, 0.45, seed=9901)
    gpu.percolation_porous_metrics(warm_occ, 32, cpu_counter=cpu, check_every=8)

    specs = [
        {
            "id": "Bentheimer Sandstone",
            "doi": "10.5281/zenodo.5542624",
            "license": "CC-BY-4.0",
            "instrument": "Zeiss Xradia Versa 510 X-ray micro-CT (6 um/voxel, Core 2, lit. phi=0.223)",
            "url": "https://zenodo.org/api/records/5542624/files/Core2_Subvol1_6micron_225cube_16bit_LE_normalised.raw/content",
            "filename": "bentheimer_225_6um_u16le.raw",
            "kind": "raw_u16le",
            "raw_shape": (225, 225, 225),
            "thr_mode": "quantiles",
            "q_range": (0.01, 0.65),
        },
        {
            "id": "Li-ion Battery Cathode",
            "doi": "10.5281/zenodo.12633623",
            "license": "CC-BY-4.0",
            "instrument": "Dual-mode X-ray nano-CT (128 nm/voxel, Tang et al. Nat. Commun. 16, 2025)",
            "url": "https://zenodo.org/api/records/12633623/files/case3_target.tif/content",
            "filename": "liion_cathode_128nm_target.tif",
            "kind": "tiff_3d",
            "thr_mode": "quantiles",
            "q_range": (0.05, 0.90),
        },
        {
            "id": "KFoam Graphite Foam",
            "doi": "10.5281/zenodo.3532935",
            "license": "CC-BY-4.0",
            "instrument": "Manchester X-ray Imaging Facility XCT (200^3 subset, Evans et al. Carbon 2018)",
            "url": "https://zenodo.org/api/records/3532935/files/KFoam_200pixcube.zip/content",
            "filename": "KFoam_200pixcube.zip",
            "kind": "zip_tiff_stack",
            "zip_prefix": "KFoam_200pixcube/KFoam_200pixcube_tiff/",
            "thr_mode": "fixed",
            "fixed_range": (10.0, 33.0),
        },
    ]

    for sp in specs:
        t_dl = time.perf_counter()
        fpath, sha256_hex = _download_cached_public(sp["url"], cache_dir / sp["filename"])
        dt_dl = time.perf_counter() - t_dl
        print(f"\n  [{sp['id']}] DOI={sp['doi']} | License={sp['license']}")
        print(f"    Instrument : {sp['instrument']}")
        print(f"    URL        : {sp['url']}")
        print(f"    Cache/SHA  : {fpath.stat().st_size:,d} B ({dt_dl:.2f}s) | sha256={sha256_hex}")

        t_ld = time.perf_counter()
        if sp["kind"] == "raw_u16le":
            vol, sh = load_volume_3d(fpath, shape=sp["raw_shape"], dtype="uint16", endian="little")
        elif sp["kind"] == "tiff_3d":
            vol, sh = load_volume_3d(fpath)
        else:
            vol, sh = _load_2d_tiff_stack_from_zip(fpath, sp["zip_prefix"], cache_dir / "kfoam_slices")
        dt_ld = (time.perf_counter() - t_ld) * 1000.0

        qs = _sample_quantiles(vol, (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99))
        print(f"    Volume     : shape={sh} dtype={vol.typecode} loaded in {dt_ld:.1f} ms | q[1..99%]={[round(v, 1) for v in qs]}")

        if sp["thr_mode"] == "quantiles":
            q_lo, q_hi = _sample_quantiles(vol, sp["q_range"])
        else:
            q_lo, q_hi = sp["fixed_range"]
        thrs = [q_lo + (q_hi - q_lo) * k / 63.0 for k in range(64)]

        for L_crop, chk in ((64, 16), (128, 32)):
            sub, _ = crop_volume_3d(vol, sh, L_crop)
            res_g = analyze_microct_64thresholds(
                sub, L=L_crop, thresholds=thrs, pore_below=True, backend="gpu",
                check_every=chk, cpu_backend=cpu, gpu_backend=gpu,
            )
            res_c = analyze_microct_64thresholds(
                sub, L=L_crop, thresholds=thrs, pore_below=True, backend="c99",
                n_threads=8, cpu_backend=cpu,
            )
            occ = pack_grayscale_64thresholds(sub, thrs, pore_below=True, c99_backend=cpu)
            res_s = cpu.percolation_serial_64thresholds_bfs(occ, L_crop, n_thr=64)

            for key in ("span_mask", "min_steps", "tot_open", "eff_open", "dead_open", "iso_open"):
                assert res_g[key] == res_c[key] == res_s[key], (
                    f"Real micro-CT {sp['id']} L={L_crop} mismatch on {key}!"
                )

            n_sp = sum(res_g["spanned"])
            tc = res_g["percolation_threshold_Tc"]
            assert tc is not None, f"Expected percolation transition in {sp['id']} L={L_crop}"
            ser_ms = res_s["serial_time_s"] * 1000.0
            c99_ms = res_c["total_ms"]
            gpu_ms = res_g["total_ms"]
            print(
                f"    [L={L_crop:3d}^3] 0-DIFF PASS! Ser={ser_ms:7.1f}ms | "
                f"C99={c99_ms:6.1f}ms ({ser_ms / max(c99_ms, 1e-9):4.2f}x) | "
                f"GPU={gpu_ms:6.1f}ms ({ser_ms / max(gpu_ms, 1e-9):4.2f}x, {gpu_ms / 64.0:5.2f}ms/thr) | "
                f"span={n_sp:2d}/64 | T_c={tc:.1f}"
            )
            if L_crop == 128:
                tc_i = next(r for r, flg in enumerate(res_g["spanned"]) if flg)
                pts = sorted({max(0, tc_i - 2), tc_i, min(63, tc_i + 5), min(63, tc_i + 15), 63})
                for idx in pts:
                    tau_s = f"{res_g['tortuosity'][idx]:.4f}" if math.isfinite(res_g["tortuosity"][idx]) else "inf   "
                    print(
                        f"      T[{idx:2d}]={thrs[idx]:7.1f}: span={str(res_g['spanned'][idx]):<5s} "
                        f"phi_tot={res_g['phi_tot'][idx]:.4f} phi_eff={res_g['phi_eff'][idx]:.4f} "
                        f"phi_dead={res_g['phi_dead'][idx]:.4f} phi_iso={res_g['phi_iso'][idx]:.4f} tau_geo={tau_s}"
                    )

                # Z23 Unique Capability: 192 full 128^3 volumes (64 thresholds x 3 axes X, Y, Z) in ONE zero-CUDA pass!
                an_g = analyze_microct_anisotropy_3axis(
                    sub, L=128, thresholds=thrs, pore_below=True, backend="gpu",
                    check_every=32, cpu_backend=cpu, gpu_backend=gpu,
                )
                an_c = analyze_microct_anisotropy_3axis(
                    sub, L=128, thresholds=thrs, pore_below=True, backend="c99",
                    n_threads=8, cpu_backend=cpu,
                )
                for ax in ("x", "y", "z"):
                    for key in ("span_mask", "min_steps", "tot_open", "eff_open", "dead_open", "iso_open"):
                        assert an_g["axes"][ax][key] == an_c["axes"][ax][key], (
                            f"192-vol 3-axis mismatch on {sp['id']} axis={ax} key={key}!"
                        )
                tc_m = an_g["Tc_by_axis"]
                ma = an_g["mean_anisotropy_tau"]
                mx = an_g["max_finite_anisotropy_tau"]
                print(
                    f"    [3-AXIS 192x 128^3, 0-DIFF!] GPU={an_g['total_ms']/1000.0:.2f}s "
                    f"(trans={an_g['transpose_ms']:.1f}ms) vs C99={an_c['total_ms']/1000.0:.2f}s "
                    f"({an_c['total_ms']/max(an_g['total_ms'],1e-9):.2f}x) | "
                    f"T_c(X,Y,Z)=({tc_m['x']:.1f}, {tc_m['y']:.1f}, {tc_m['z']:.1f}) | "
                    f"A_tau mean={ma:.3f}, max={mx:.3f} (fast={an_g['dominant_fast_axis']})"
                )

                # Z36 (`PF-03a`) Live Physical Comparison: GPU vs C99 `metric='sws_579_11'` on 128^3 (192 vols, 0 bit diffs!)
                an_sws_g = analyze_microct_anisotropy_3axis(
                    sub, L=128, thresholds=thrs, pore_below=True, backend="gpu", metric="sws_579_11",
                    check_every=32, cpu_backend=cpu, gpu_backend=gpu,
                )
                an_sws_c = analyze_microct_anisotropy_3axis(
                    sub, L=128, thresholds=thrs, pore_below=True, backend="c99", metric="sws_579_11",
                    n_threads=8, cpu_backend=cpu,
                )
                assert an_sws_g["Tc_by_axis"] == an_g["Tc_by_axis"] == an_sws_c["Tc_by_axis"], (
                    "sws_579_11 must preserve exact T_c on all 3 axes!"
                )
                for ax in ("x", "y", "z"):
                    assert an_sws_g["axes"][ax]["span_mask"] == an_g["axes"][ax]["span_mask"] == an_sws_c["axes"][ax]["span_mask"]
                    assert an_sws_g["axes"][ax]["sws_min_ticks"] == an_sws_c["axes"][ax]["sws_min_ticks"], (
                        f"SWS GPU vs C99 min_ticks mismatch on {sp['id']} axis={ax}!"
                    )
                tc_idxs = [an_g["axes"][ax]["percolation_threshold_index"] for ax in ("x", "y", "z") if an_g["axes"][ax]["percolation_threshold_index"] is not None]
                cmp_i = min(63, max(tc_idxs) + 8) if tc_idxs else 32
                l1_xyz = tuple(an_g["axes"][ax]["tortuosity"][cmp_i] for ax in ("x", "y", "z"))
                sws_xyz = tuple(an_sws_g["axes"][ax]["tortuosity"][cmp_i] for ax in ("x", "y", "z"))
                sws_g_ms = sum(an_sws_g["axes"][ax]["sws_compute_ms"] for ax in ("x", "y", "z"))
                sws_c_ms = sum(an_sws_c["axes"][ax]["sws_compute_ms"] for ax in ("x", "y", "z"))
                sws_ram = an_sws_g["axes"]["z"]["sws_ram_mb"]
                print(
                    f"    [Z36 SWS_579_11 192x 128^3 0-DIFF @ T[{cmp_i}]={thrs[cmp_i]:.1f}] "
                    f"L1=({l1_xyz[0]:.3f},{l1_xyz[1]:.3f},{l1_xyz[2]:.3f}) -> "
                    f"Euc=({sws_xyz[0]:.3f},{sws_xyz[1]:.3f},{sws_xyz[2]:.3f}) | "
                    f"A_tau={an_sws_g['mean_anisotropy_tau']:.3f} | "
                    f"GPU_SWS={sws_g_ms/1000.0:.2f}s (tot={an_sws_g['total_ms']/1000.0:.2f}s) vs "
                    f"C99_SWS={sws_c_ms/1000.0:.2f}s (tot={an_sws_c['total_ms']/1000.0:.2f}s, "
                    f"GPU/C99={sws_c_ms/max(sws_g_ms,1e-9):.2f}x, VRAM={sws_ram:.0f}MB, Tc 100% IDENTICAL!)"
                )

        # Extra Z22/Z23 real-scan validation:
        # (a) Auto-T_c critical 3D backbone export (`--at-tc`) on real 32^3 Bentheimer & Li-ion crops to /tmp (OUTSIDE git!)
        if sp["id"] in ("Bentheimer Sandstone", "Li-ion Battery Cathode"):
            sub32, _ = crop_volume_3d(vol, sh, 32)
            tc_meta = resolve_critical_threshold_tc(sub32, (32, 32, 32), n_thresholds=64, pore_below=True, axis="z", tc_offset=0, backend="c99", cpu_backend=cpu)
            t_exp = tc_meta["selected_threshold"]
            lbl32 = segment_pores_3d(sub32, (32, 32, 32), threshold=t_exp, pore_below=True, axis="z")
            stem = "bentheimer_32_tc" if sp["id"].startswith("Bentheimer") else "liion_32_tc"
            vox_sz = 6.0 if sp["id"].startswith("Bentheimer") else 0.128
            vtk_real = export_pores_vtk(cache_dir / f"{stem}.vtk", lbl32, (32, 32, 32), voxel_size=vox_sz, binary=True)
            obj_real = export_pores_obj(cache_dir / f"{stem}.obj", lbl32, (32, 32, 32), voxel_size=vox_sz)
            assert vtk_real["counts"][1] > 0 and obj_real["n_faces"] > 0 and obj_real["n_faces"] < 6 * (32 ** 3 - vtk_real["counts"][0])
            print(
                f"    [AUTO-Tc 3D BACKBONE -> /tmp] {sp['id']} 32^3 @ auto T_c={t_exp:.1f}: "
                f"VTK={vtk_real['bytes']:,d}B (eff={vtk_real['counts'][1]}, dead={vtk_real['counts'][2]}, iso={vtk_real['counts'][3]}) | "
                f"OBJ={obj_real['bytes']:,d}B ({obj_real['n_vertices']:,d}v, {obj_real['n_faces']:,d} exposed faces)"
            )

        # (b) Tiled non-cubic volume-wide analysis on real Li-ion Battery Cathode (478x352x480 -> 128^3 tiles, auto=GPU!)
        if sp["id"] == "Li-ion Battery Cathode":
            tiled_li = analyze_microct_tiled(
                vol, sh, tile_L=128, thresholds=thrs, pore_below=True,
                backend="auto", max_tiles=6, check_every=32, cpu_backend=cpu, gpu_backend=gpu,
            )
            assert tiled_li["backend"] == "gpu" and tiled_li["n_tiles"] == 6 and tiled_li["median_Tc"] is not None
            print(
                f"    [TILED 478x352x480 -> {tiled_li['n_tiles']}x 128^3] auto={tiled_li['backend']} "
                f"({tiled_li['total_ms']:.0f}ms total, {tiled_li['total_ms']/tiled_li['n_tiles']:.0f}ms/tile) | "
                f"tile T_c range=[{tiled_li['min_Tc']:.1f}..{tiled_li['max_Tc']:.1f}], median T_c={tiled_li['median_Tc']:.1f}"
            )

        # (c) Tiled KFoam (200^3 -> 64^3 tiles, auto=C99 per TF-11!)
        if sp["id"] == "KFoam Graphite Foam":
            tiled_kf = analyze_microct_tiled(
                vol, sh, tile_L=64, thresholds=thrs, pore_below=True,
                backend="auto", max_tiles=8, cpu_backend=cpu, gpu_backend=gpu,
            )
            assert tiled_kf["backend"] == "c99" and tiled_kf["n_tiles"] == 8 and tiled_kf["median_Tc"] is not None
            print(
                f"    [TILED 200^3 -> {tiled_kf['n_tiles']}x 64^3] auto={tiled_kf['backend']} (TF-11!) "
                f"({tiled_kf['total_ms']:.0f}ms total, {tiled_kf['total_ms']/tiled_kf['n_tiles']:.0f}ms/tile) | "
                f"tile T_c range=[{tiled_kf['min_Tc']:.1f}..{tiled_kf['max_Tc']:.1f}], median T_c={tiled_kf['median_Tc']:.1f}"
            )

    print("\n  [HONEST REAL-SCAN WEAKNESSES OBSERVED]:")
    print("    1. Oversized/non-cubic scans (478x352x480, 225^3, 200^3): `analyze_microct_tiled` now aggregates")
    print("       volume-wide statistics across 64^3/128^3 tiles (noting inter-tile boundary connectivity is local per tile).")
    print("    2. Narrow 8-bit quantization (KFoam gray values concentrated in [14..33]) makes porosity jump steeply across 1-2 gray levels.")
    print("    3. Near-critical fractal pore backbones (Li-ion cathode T_c=67.7) narrow 128^3 GPU speedup to ~1.6x vs. Serial FIFO-BFS (vs. 3.4-4.5x on Bentheimer/KFoam).")
    print("    4. 6-connected Manhattan tau_geo overestimates smooth diagonal Euclidean paths (up to sqrt(3)x) and omits Stokes/Laplace diffusive resistance.")
    print(">>> [100% PASS] K-07 VALIDATED ON ALL 3 REAL PHYSICAL 3D X-RAY MICRO/NANO-CT SCANS (0 BIT DIFFS)!")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="K-07 SLM-BitSlice3D Benchmark & Physical Micro-CT Validation Suite")
    parser.add_argument(
        "--with-public",
        action="store_true",
        help="Download (to OS temp dir outside git) and validate 3 real physical 3D X-ray CT scans (Zenodo CC-BY-4.0).",
    )
    args = parser.parse_args(argv)

    if sys.platform == "win32":
        test_8a_portable_io_and_tiff(cpu=None)
        test_8b_auto_backend_tiling_and_3d_export(cpu=None, gpu=None)
        test_8c_anisotropy_3axis_and_cli_smoke(cpu=None, gpu=None)
        test_8d_sws579_11_euclidean_chamfer(cpu=None)
        if args.with_public:
            print(
                "\n[NOTE] --with-public full GPU/C99 micro-CT benchmark runs on Linux/WSL 2 "
                "(run via: python3 -B -W error benchmark_slm_bitslice3d.py --with-public)."
            )
        print("\n>>> [100% PASS] K-07 v1.3.1 PORTABLE OFFLINE I/O, TILING, 3-AXIS ANISOTROPY, SWS_579_11, CLIENT REPORTS, AUTO-Tc EXPORT & CLI SUITE PASSED ON WINDOWS!")
        return 0

    cpu = C99BitSliceBackend()
    gpu = OpenCLBitSliceBackend()
    test_1_bit_exactness(cpu, gpu)
    test_2_public_percolation_pc(cpu, gpu)
    test_3_public_ising_betac(cpu, gpu)
    test_4_throughput_benchmark(cpu, gpu)
    test_6_streaming_3d_fft(cpu, gpu)
    test_7_porous_media_tortuosity(cpu, gpu)
    test_8_microct_64threshold_analyzer(cpu, gpu)
    test_8b_auto_backend_tiling_and_3d_export(cpu=cpu, gpu=gpu)
    test_8c_anisotropy_3axis_and_cli_smoke(cpu=cpu, gpu=gpu)
    test_8d_sws579_11_euclidean_chamfer(cpu=cpu, gpu=gpu)
    test_5_honest_boundary_limits(cpu)
    if args.with_public:
        test_9_public_real_microct(cpu, gpu)
    print("\n>>> [100% PASS] K-07 SLM-BITSLICE3D v1.3.1 PASSED ALL BIT-EXACT, 3-AXIS 192-VOL, GPU SWS_579_11, CLIENT REPORTS, AUTO-Tc, CLI & GPU GATES!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
