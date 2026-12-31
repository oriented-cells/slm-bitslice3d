"""SLM-BitSlice3D (K-07 Prototype): Portable 64-Replica Bit-Sliced 3D Lattice Runtime
(C99+OpenMP + OpenCL 2D-SLM GPU via stdlib `ctypes`, ZERO NVIDIA CUDA & ZERO pip dependencies!).

Works on:
  - Linux / WSL 2: auto-compiles `slm_bitslice3d.c` into `/tmp/slm_bitslice3d_build/libslm_bitslice3d.so`
    (zero binary artifacts inside the repo!) and loads `libOpenCL.so.1` for Intel Arc / AMD / NVIDIA GPU.
  - Windows / Pure Python: clean NumPy reference fallback when C/OpenCL is unavailable.
"""

from __future__ import annotations

import argparse
import array
import ast
import ctypes
import html
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__version__ = "1.3.1"

# Empirical TF-11 threshold: for cubic porous percolation with L <= 64, C99/OpenMP beats
# OpenCL GPU due to host-sync/kernel-dispatch overhead; for L >= 96, OpenCL 2D-SLM GPU wins.
AUTO_GPU_MIN_L: int = 96

_HERE = Path(__file__).resolve().parent


def _locate_kernel_file(filename: str) -> Path:
    for cand in (
        _HERE / filename,
        _HERE / "slm_bitslice3d_kernels" / filename,
        Path(sys.prefix) / "share" / "slm_bitslice3d" / filename,
    ):
        if cand.is_file():
            return cand
    try:
        import importlib.resources as _ilr

        pkg_res = _ilr.files("slm_bitslice3d_kernels").joinpath(filename)
        cand_pkg = Path(str(pkg_res))
        if cand_pkg.is_file():
            return cand_pkg
    except Exception:
        pass
    return _HERE / filename


_C_SRC = _locate_kernel_file("slm_bitslice3d.c")
_CL_SRC = _locate_kernel_file("slm_bitslice3d.cl")
_TMP_BUILD = Path("/tmp/slm_bitslice3d_build")
_SO_PATH = _TMP_BUILD / f"libslm_bitslice3d_{__version__.replace('.', '_')}.so"


def _splitmix64_py(x: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def _zeros_u64(n: int) -> array.array:
    buf = array.array("Q")
    buf.frombytes(bytes(n * 8))
    return buf


def make_random_bitplanes_u64(n_cells: int, prob: float, seed: int) -> array.array:
    """Fill `array('Q')` of length `n_cells` where each of the 64 bit-planes is independently 1
    with probability `prob` (using 16-bit bit-parallel comparator — zero NumPy required!)."""
    q16 = max(0, min(65536, int(round(prob * 65536.0))))
    buf = array.array("Q", [0]) * n_cells
    if q16 == 0:
        return buf
    if q16 >= 65536:
        mask = 0xFFFFFFFFFFFFFFFF
        for i in range(n_cells):
            buf[i] = mask
        return buf

    mask = 0xFFFFFFFFFFFFFFFF
    st = seed & mask
    # For speed when filling large grids on CPU, generate 64-bit random bitplanes via 16-bit comparator
    # using a fast local loop (or delegate to C when available!)
    bits = [(q16 >> b) & 1 for b in range(16)]
    for i in range(n_cells):
        lt = 0
        for b in range(16):
            st = (st + 0x9E3779B97F4A7C15) & mask
            r = _splitmix64_py(st)
            inv_r = (~r) & mask
            if bits[b]:
                lt = inv_r | lt
            else:
                lt = inv_r & lt
        buf[i] = lt
    return buf


class C99BitSliceBackend:
    """Compiled C99 + OpenMP backend (`libslm_bitslice3d.so` built into `/tmp/`)."""

    def __init__(self) -> None:
        if sys.platform == "win32":
            raise RuntimeError("C99 backend runs on Linux/WSL 2")
        gcc = shutil.which("gcc")
        if not gcc:
            raise RuntimeError("gcc not found on PATH")
        _TMP_BUILD.mkdir(parents=True, exist_ok=True)
        if (not _SO_PATH.is_file()) or (_SO_PATH.stat().st_mtime < _C_SRC.stat().st_mtime):
            res = subprocess.run(
                [gcc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(_C_SRC), "-o", str(_SO_PATH)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"gcc failed: {res.stderr.strip()}")
        lib = ctypes.CDLL(str(_SO_PATH))
        u64p = ctypes.POINTER(ctypes.c_uint64)
        i64p = ctypes.POINTER(ctypes.c_int64)
        lib.ising3d_bitsliced64_sweeps.argtypes = [
            u64p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int,
        ]
        lib.ising3d_bitsliced64_sweeps.restype = ctypes.c_int
        lib.ising3d_bitsliced64_magnetization.argtypes = [u64p, ctypes.c_int, i64p]
        lib.ising3d_bitsliced64_magnetization.restype = ctypes.c_int
        lib.percolation3d_bitsliced64_flood.argtypes = [
            u64p, u64p, u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u64p, ctypes.POINTER(ctypes.c_int),
        ]
        lib.percolation3d_bitsliced64_flood.restype = ctypes.c_int
        lib.fill_random_bitplanes_q16.argtypes = [u64p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64]
        lib.fill_random_bitplanes_q16.restype = ctypes.c_int
        i32p = ctypes.POINTER(ctypes.c_int32)
        lib.bitsliced64_project_planes_3dirs.argtypes = [
            u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, i32p, i32p
        ]
        lib.bitsliced64_project_planes_3dirs.restype = ctypes.c_int
        lib.percolation3d_bitsliced64_porous_metrics.argtypes = [
            u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u64p, i32p, i64p, i64p, i64p,
        ]
        lib.percolation3d_bitsliced64_porous_metrics.restype = ctypes.c_int
        lib.count_porous_masks64.argtypes = [
            u64p, u64p, u64p, ctypes.c_int, i64p, i64p, i64p
        ]
        lib.count_porous_masks64.restype = ctypes.c_int
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        f32p = ctypes.POINTER(ctypes.c_float)
        f64p = ctypes.POINTER(ctypes.c_double)
        lib.pack_u8_64thresholds.argtypes = [u8p, ctypes.c_int, f64p, ctypes.c_int, ctypes.c_int, u64p]
        lib.pack_u8_64thresholds.restype = ctypes.c_int
        lib.pack_u16_64thresholds.argtypes = [u16p, ctypes.c_int, f64p, ctypes.c_int, ctypes.c_int, u64p]
        lib.pack_u16_64thresholds.restype = ctypes.c_int
        lib.pack_f32_64thresholds.argtypes = [f32p, ctypes.c_int, f64p, ctypes.c_int, ctypes.c_int, u64p]
        lib.pack_f32_64thresholds.restype = ctypes.c_int
        lib.percolation3d_serial_64thresholds_bfs.argtypes = [
            u64p, ctypes.c_int, ctypes.c_int, u64p, i32p, i64p, i64p, i64p
        ]
        lib.percolation3d_serial_64thresholds_bfs.restype = ctypes.c_int
        lib.generate_microct_phantom_u8.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64
        ]
        lib.generate_microct_phantom_u8.restype = ctypes.c_int
        lib.transpose_u64_axis_to_z.argtypes = [u64p, u64p, ctypes.c_int, ctypes.c_int]
        lib.transpose_u64_axis_to_z.restype = ctypes.c_int
        lib.percolation3d_bitsliced64_sws579_11.argtypes = [
            u64p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            u64p, i32p, ctypes.POINTER(ctypes.c_int),
        ]
        lib.percolation3d_bitsliced64_sws579_11.restype = ctypes.c_int
        self.lib = lib

    def percolation_sws579_11(
        self,
        occ: array.array,
        L: int,
        active_mask: int = 0xFFFFFFFFFFFFFFFF,
        max_ticks: int = 20480,
        n_threads: int = 8,
    ) -> dict:
        """Strictly convex wall-safe 2-ring bit-sliced Euclidean Chamfer (`sws_579_11`, PF-03a).
        Weights: face=5, edge=7, corner=9, knight(+-2,+-1,0)=11; scale_denom=5.0.
        Zero diagonal tunneling across 1-voxel walls; 100% preserves `span_mask` and `T_c`."""
        p_occ = ctypes.cast(occ.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        span = ctypes.c_uint64(0)
        min_ticks = (ctypes.c_int32 * 64)()
        ticks_run = ctypes.c_int(0)
        t0 = time.perf_counter()
        rc = self.lib.percolation3d_bitsliced64_sws579_11(
            p_occ, L, ctypes.c_uint64(active_mask & 0xFFFFFFFFFFFFFFFF),
            int(max_ticks), int(n_threads),
            ctypes.byref(span), min_ticks, ctypes.byref(ticks_run),
        )
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"percolation3d_bitsliced64_sws579_11 failed rc={rc}")
        mt_list = [int(min_ticks[r]) for r in range(64)]
        denom = 5.0 * float(L - 1) if L >= 2 else 1.0
        tau_list = [(mt / denom) if (L >= 2 and mt > 0) else float("inf") for mt in mt_list]
        return {
            "span_mask": int(span.value),
            "min_ticks": mt_list,
            "tortuosity": tau_list,
            "ticks_run": int(ticks_run.value),
            "compute_ms": dt * 1000.0,
            "ram_mb": round(12 * (L ** 3) * 8 / (1024.0 * 1024.0), 2),
        }

    def transpose_axis_to_z(self, occ: array.array, L: int, axis: int) -> array.array:
        """Move `axis` (`0=X`, `1=Y`, `2=Z`) to the inner Z propagation axis in C99/OpenMP."""
        if axis == 2:
            return occ
        out = _zeros_u64(L * L * L)
        rc = self.lib.transpose_u64_axis_to_z(
            ctypes.cast(occ.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64)),
            ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64)),
            L,
            int(axis),
        )
        if rc != 0:
            raise RuntimeError(f"transpose_u64_axis_to_z failed rc={rc}")
        return out

    def pack_64thresholds(
        self, vol: array.array, thresholds: Sequence[float], pore_below: bool = True
    ) -> array.array:
        n_thr = len(thresholds)
        if not (1 <= n_thr <= 64):
            raise ValueError(f"Expected 1..64 thresholds, got {n_thr}")
        n = len(vol)
        out = _zeros_u64(n)
        thr_c = (ctypes.c_double * n_thr)(*(float(t) for t in thresholds))
        p_out = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        pb = 1 if pore_below else 0
        if vol.typecode == "B":
            rc = self.lib.pack_u8_64thresholds(
                ctypes.cast(vol.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8)),
                n, thr_c, n_thr, pb, p_out,
            )
        elif vol.typecode == "H":
            rc = self.lib.pack_u16_64thresholds(
                ctypes.cast(vol.buffer_info()[0], ctypes.POINTER(ctypes.c_uint16)),
                n, thr_c, n_thr, pb, p_out,
            )
        elif vol.typecode == "f":
            rc = self.lib.pack_f32_64thresholds(
                ctypes.cast(vol.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
                n, thr_c, n_thr, pb, p_out,
            )
        else:
            raise TypeError(f"Unsupported array typecode for C99 packing: {vol.typecode!r}")
        if rc != 0:
            raise RuntimeError(f"C99 pack_64thresholds failed rc={rc}")
        return out

    def percolation_serial_64thresholds_bfs(
        self, occ: array.array, L: int, n_thr: int = 64
    ) -> dict:
        """Optimized C99 single-threaded 64x serial FIFO queue-BFS reference (apples-to-apples baseline)."""
        p_occ = ctypes.cast(occ.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        span = ctypes.c_uint64(0)
        min_steps = (ctypes.c_int32 * 64)()
        tot_open = (ctypes.c_int64 * 64)()
        eff_open = (ctypes.c_int64 * 64)()
        dead_open = (ctypes.c_int64 * 64)()
        t0 = time.perf_counter()
        rc = self.lib.percolation3d_serial_64thresholds_bfs(
            p_occ, L, n_thr, ctypes.byref(span), min_steps, tot_open, eff_open, dead_open
        )
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"percolation3d_serial_64thresholds_bfs failed rc={rc}")
        N = L * L * L
        steps_list = [int(min_steps[r]) for r in range(64)]
        tort_list = [s / float(L - 1) if (L >= 2 and s > 0) else float("inf") for s in steps_list]
        tot_list = [int(tot_open[r]) for r in range(64)]
        eff_list = [int(eff_open[r]) for r in range(64)]
        dead_list = [int(dead_open[r]) for r in range(64)]
        iso_list = [tot_list[r] - eff_list[r] - dead_list[r] for r in range(64)]
        return {
            "span_mask": int(span.value),
            "min_steps": steps_list,
            "tortuosity": tort_list,
            "tot_open": tot_list,
            "eff_open": eff_list,
            "dead_open": dead_list,
            "iso_open": iso_list,
            "phi_tot": [v / N for v in tot_list],
            "phi_eff": [v / N for v in eff_list],
            "phi_dead": [v / N for v in dead_list],
            "phi_iso": [v / N for v in iso_list],
            "serial_time_s": dt,
        }

    def generate_microct_phantom_u8(
        self,
        L: int,
        n_spheres: int,
        r_min: float,
        r_max: float,
        noise_sigma: float = 10.0,
        seed: int = 20261229,
    ) -> array.array:
        """Deterministic 3D overlapping-sphere porous electrode micro-CT phantom (PSF blur + shot noise)."""
        vol = array.array("B", [0]) * (L * L * L)
        rc = self.lib.generate_microct_phantom_u8(
            ctypes.cast(vol.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8)),
            L, n_spheres, float(r_min), float(r_max), float(noise_sigma), int(seed),
        )
        if rc != 0:
            raise RuntimeError(f"generate_microct_phantom_u8 failed rc={rc}")
        return vol

    def count_porous_masks(
        self, occ: array.array, wet_down: array.array, wet_up: array.array
    ) -> Tuple[List[int], List[int], List[int]]:
        n = len(occ)
        tot = (ctypes.c_int64 * 64)()
        eff = (ctypes.c_int64 * 64)()
        dead = (ctypes.c_int64 * 64)()
        rc = self.lib.count_porous_masks64(
            ctypes.cast(occ.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64)),
            ctypes.cast(wet_down.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64)),
            ctypes.cast(wet_up.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64)),
            n, tot, eff, dead,
        )
        if rc != 0:
            raise RuntimeError(f"count_porous_masks64 failed rc={rc}")
        return ([int(tot[r]) for r in range(64)], [int(eff[r]) for r in range(64)], [int(dead[r]) for r in range(64)])

    def project_planes_3dirs(
        self, grid: array.array, L: int, n_rep: int = 64, signed_spin: bool = True
    ) -> Tuple[array.array, array.array, array.array]:
        """Single-pass exact O(L) crystallographic plane projections along (1,0,0), (1,1,0), (1,1,1)."""
        sz = n_rep * L
        p100 = array.array("i", [0]) * sz
        p110 = array.array("i", [0]) * sz
        p111 = array.array("i", [0]) * sz
        ptr = ctypes.cast(grid.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        rc = self.lib.bitsliced64_project_planes_3dirs(
            ptr, L, n_rep, 1 if signed_spin else 0,
            ctypes.cast(p100.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(p110.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(p111.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(f"bitsliced64_project_planes_3dirs failed rc={rc}")
        return p100, p110, p111

    def percolation_porous_metrics(
        self, occ: array.array, L: int, max_iters: int = 4096, n_threads: int = 8
    ) -> dict:
        """Exact 64-replica porous-media analysis: geodesic tortuosity, effective/dead/isolated porosity."""
        p_occ = ctypes.cast(occ.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        span = ctypes.c_uint64(0)
        min_steps = (ctypes.c_int32 * 64)()
        tot_open = (ctypes.c_int64 * 64)()
        eff_open = (ctypes.c_int64 * 64)()
        dead_open = (ctypes.c_int64 * 64)()
        rc = self.lib.percolation3d_bitsliced64_porous_metrics(
            p_occ, L, max_iters, n_threads,
            ctypes.byref(span), min_steps, tot_open, eff_open, dead_open,
        )
        if rc != 0:
            raise RuntimeError(f"percolation3d_bitsliced64_porous_metrics failed rc={rc}")
        N = L * L * L
        steps_list = [int(min_steps[r]) for r in range(64)]
        tort_list = [s / float(L - 1) if (L >= 2 and s > 0) else float("inf") for s in steps_list]
        tot_list = [int(tot_open[r]) for r in range(64)]
        eff_list = [int(eff_open[r]) for r in range(64)]
        dead_list = [int(dead_open[r]) for r in range(64)]
        iso_list = [tot_list[r] - eff_list[r] - dead_list[r] for r in range(64)]
        return {
            "span_mask": int(span.value),
            "min_steps": steps_list,
            "tortuosity": tort_list,
            "tot_open": tot_list,
            "eff_open": eff_list,
            "dead_open": dead_list,
            "iso_open": iso_list,
            "phi_tot": [v / N for v in tot_list],
            "phi_eff": [v / N for v in eff_list],
            "phi_dead": [v / N for v in dead_list],
            "phi_iso": [v / N for v in iso_list],
        }

    def random_bitplanes(self, n_cells: int, prob: float, seed: int) -> array.array:
        q16 = max(0, min(65536, int(round(prob * 65536.0))))
        buf = array.array("Q", [0]) * n_cells
        ptr = ctypes.cast(buf.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        rc = self.lib.fill_random_bitplanes_q16(ptr, n_cells, q16, seed)
        if rc != 0:
            raise RuntimeError(f"fill_random_bitplanes_q16 failed rc={rc}")
        return buf

    def ising_sweeps(
        self, spins: array.array, L: int, n_sweeps: int, beta: float, seed: int, n_threads: int = 8
    ) -> None:
        p4 = int(round(math.exp(-4.0 * beta) * 65536.0))
        p8 = int(round(math.exp(-8.0 * beta) * 65536.0))
        p12 = int(round(math.exp(-12.0 * beta) * 65536.0))
        ptr = ctypes.cast(spins.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        rc = self.lib.ising3d_bitsliced64_sweeps(ptr, L, n_sweeps, p4, p8, p12, seed, n_threads)
        if rc != 0:
            raise RuntimeError(f"ising3d_bitsliced64_sweeps failed rc={rc}")

    def ising_magnetization(self, spins: array.array, L: int) -> List[int]:
        out = (ctypes.c_int64 * 64)()
        ptr = ctypes.cast(spins.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        rc = self.lib.ising3d_bitsliced64_magnetization(ptr, L, out)
        if rc != 0:
            raise RuntimeError(f"ising3d_bitsliced64_magnetization failed rc={rc}")
        return [int(out[r]) for r in range(64)]

    def percolation_flood(
        self, occ: array.array, L: int, max_iters: int = 4096, n_threads: int = 8
    ) -> Tuple[int, int, array.array]:
        n = L * L * L
        buf_a = array.array("Q", [0]) * n
        buf_b = array.array("Q", [0]) * n
        p_occ = ctypes.cast(occ.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        p_a = ctypes.cast(buf_a.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        p_b = ctypes.cast(buf_b.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        span = ctypes.c_uint64(0)
        iters = ctypes.c_int(0)
        rc = self.lib.percolation3d_bitsliced64_flood(
            p_occ, p_a, p_b, L, max_iters, n_threads, ctypes.byref(span), ctypes.byref(iters)
        )
        if rc != 0:
            raise RuntimeError(f"percolation3d_bitsliced64_flood failed rc={rc}")
        return int(span.value), int(iters.value), buf_a


class OpenCLBitSliceBackend:
    """Thin stdlib `ctypes` OpenCL 2D-SLM GPU backend (Intel Arc / AMD / NVIDIA, 0 headers)."""

    def __init__(self) -> None:
        if sys.platform == "win32":
            raise RuntimeError("OpenCL ctypes backend targets Linux/WSL 2 libOpenCL.so.1")
        lib = ctypes.CDLL("libOpenCL.so.1")
        self.lib = lib
        c_int, c_uint, c_ulong, c_size_t, c_void_p, c_char_p = (
            ctypes.c_int, ctypes.c_uint, ctypes.c_ulong, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p
        )
        lib.clCreateContext.restype = c_void_p
        lib.clCreateCommandQueueWithProperties.restype = c_void_p
        lib.clCreateProgramWithSource.restype = c_void_p
        lib.clCreateKernel.restype = c_void_p
        lib.clCreateBuffer.restype = c_void_p

        plat = c_void_p()
        nplat = c_uint()
        self._chk(lib.clGetPlatformIDs(1, ctypes.byref(plat), ctypes.byref(nplat)), "clGetPlatformIDs")
        dev = c_void_p()
        ndev = c_uint()
        self._chk(lib.clGetDeviceIDs(plat, c_ulong(4), 1, ctypes.byref(dev), ctypes.byref(ndev)), "clGetDeviceIDs")
        self.dev = dev

        name_buf = ctypes.create_string_buffer(256)
        lib.clGetDeviceInfo(dev, c_uint(0x102B), 256, name_buf, None)
        self.device_name = name_buf.value.decode("utf-8", errors="replace").strip()

        err = c_int()
        self.ctx = lib.clCreateContext(None, 1, ctypes.byref(dev), None, None, ctypes.byref(err))
        self._chk(err.value, "clCreateContext")
        self.queue = lib.clCreateCommandQueueWithProperties(self.ctx, dev, None, ctypes.byref(err))
        self._chk(err.value, "clCreateCommandQueueWithProperties")

        src = _CL_SRC.read_bytes()
        src_ptr = c_char_p(src)
        src_len = c_size_t(len(src))
        self.prog = lib.clCreateProgramWithSource(self.ctx, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err))
        self._chk(err.value, "clCreateProgramWithSource")
        rc = lib.clBuildProgram(self.prog, 1, ctypes.byref(dev), b"-cl-std=CL1.2", None, None)
        if rc != 0:
            log_sz = c_size_t(0)
            lib.clGetProgramBuildInfo(self.prog, dev, c_uint(0x1183), 0, None, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            lib.clGetProgramBuildInfo(self.prog, dev, c_uint(0x1183), log_sz, log_buf, None)
            raise RuntimeError(f"clBuildProgram failed ({rc}):\n{log_buf.value.decode('utf-8', errors='replace')}")

        self.k_ising = lib.clCreateKernel(self.prog, b"ising3d_checkerboard_slm", ctypes.byref(err))
        self._chk(err.value, "clCreateKernel(ising)")
        self.k_perc = lib.clCreateKernel(self.prog, b"percolation3d_step_slm", ctypes.byref(err))
        self._chk(err.value, "clCreateKernel(perc)")
        self.k_perc_tort = lib.clCreateKernel(self.prog, b"percolation3d_step_tortuosity_slm", ctypes.byref(err))
        self._chk(err.value, "clCreateKernel(perc_tort)")
        self.k_perc_inplace = lib.clCreateKernel(self.prog, b"percolation3d_step_inplace_slm", ctypes.byref(err))
        self._chk(err.value, "clCreateKernel(perc_inplace)")
        self.k_sws_seed = lib.clCreateKernel(self.prog, b"percolation3d_sws579_11_seed_top", ctypes.byref(err))
        self._chk(err.value, "clCreateKernel(sws_seed)")
        self.k_sws_step = lib.clCreateKernel(self.prog, b"percolation3d_sws579_11_step", ctypes.byref(err))
        self._chk(err.value, "clCreateKernel(sws_step)")

    @staticmethod
    def _chk(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"OpenCL {label} failed with code {rc}")

    def _set_arg(self, kern: ctypes.c_void_p, idx: int, val) -> None:
        self._chk(
            self.lib.clSetKernelArg(kern, ctypes.c_uint(idx), ctypes.c_size_t(ctypes.sizeof(val)), ctypes.byref(val)),
            f"clSetKernelArg({idx})",
        )

    def ising_sweeps(
        self, spins: array.array, L: int, n_sweeps: int, beta: float, seed: int
    ) -> float:
        """Run `n_sweeps` on GPU; updates `spins` in-place and returns pure GPU kernel time (s)."""
        import time

        n_bytes = len(spins) * 8
        err = ctypes.c_int()
        # CL_MEM_READ_WRITE = 1, CL_MEM_COPY_HOST_PTR = 32
        host_ptr = ctypes.c_void_p(spins.buffer_info()[0])
        buf = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(n_bytes), host_ptr, ctypes.byref(err)
        )
        self._chk(err.value, "clCreateBuffer(spins)")
        try:
            p4 = ctypes.c_uint32(int(round(math.exp(-4.0 * beta) * 65536.0)))
            p8 = ctypes.c_uint32(int(round(math.exp(-8.0 * beta) * 65536.0)))
            p12 = ctypes.c_uint32(int(round(math.exp(-12.0 * beta) * 65536.0)))
            cL = ctypes.c_int(L)

            gz = (((L // 2) + 7) // 8) * 8
            gy = ((L + 15) // 16) * 16
            gws = (ctypes.c_size_t * 3)(gz, gy, L)
            lws = (ctypes.c_size_t * 3)(8, 16, 1)

            self._set_arg(self.k_ising, 0, ctypes.c_void_p(buf))
            self._set_arg(self.k_ising, 1, cL)
            self._set_arg(self.k_ising, 3, p4)
            self._set_arg(self.k_ising, 4, p8)
            self._set_arg(self.k_ising, 5, p12)

            self._chk(self.lib.clFinish(self.queue), "clFinish(pre)")
            t0 = time.perf_counter()
            for sw in range(n_sweeps):
                for par in range(2):
                    salt = (seed ^ (((sw * 2 + par + 1) * 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                    self._set_arg(self.k_ising, 2, ctypes.c_int(par))
                    self._set_arg(self.k_ising, 6, ctypes.c_uint64(salt))
                    self._chk(
                        self.lib.clEnqueueNDRangeKernel(self.queue, self.k_ising, 3, None, gws, lws, 0, None, None),
                        "clEnqueueNDRangeKernel(ising)",
                    )
            self._chk(self.lib.clFinish(self.queue), "clFinish(ising)")
            dt_gpu = time.perf_counter() - t0

            self._chk(
                self.lib.clEnqueueReadBuffer(
                    self.queue, ctypes.c_void_p(buf), ctypes.c_uint(1), ctypes.c_size_t(0),
                    ctypes.c_size_t(n_bytes), host_ptr, 0, None, None
                ),
                "clEnqueueReadBuffer(spins)",
            )
            return dt_gpu
        finally:
            self.lib.clReleaseMemObject(ctypes.c_void_p(buf))

    def percolation_flood(
        self, occ: array.array, L: int, max_iters: int = 4096, check_every: int = 16
    ) -> Tuple[int, int, array.array, float]:
        """Run 64-replica 3D percolation flood-fill on GPU. Checks convergence flag every
        `check_every` iterations to avoid per-iteration host sync!"""
        import time

        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        if L < 2:
            return 0, 0, array.array("Q", [occ[0]]), 0.0

        n = L * L * L
        n_bytes = n * 8
        wet = array.array("Q", [0]) * n
        L2 = L * L
        for x in range(L):
            for y in range(L):
                idx = x * L2 + y * L
                wet[idx] = occ[idx]

        err = ctypes.c_int()
        b_occ = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(4 | 32), ctypes.c_size_t(n_bytes),
            ctypes.c_void_p(occ.buffer_info()[0]), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(occ)")
        b_a = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(n_bytes),
            ctypes.c_void_p(wet.buffer_info()[0]), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(wet_a)")
        b_b = self.lib.clCreateBuffer(self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(n_bytes), None, ctypes.byref(err))
        self._chk(err.value, "clCreateBuffer(wet_b)")
        flag_host = ctypes.c_uint32(0)
        b_flag = self.lib.clCreateBuffer(self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(4), None, ctypes.byref(err))
        self._chk(err.value, "clCreateBuffer(flag)")

        try:
            gx = ((L + 15) // 16) * 16
            gy = ((L + 15) // 16) * 16
            gws = (ctypes.c_size_t * 3)(gx, gy, L)
            lws = (ctypes.c_size_t * 3)(16, 16, 1)
            cL = ctypes.c_int(L)
            zero = ctypes.c_uint32(0)

            self._set_arg(self.k_perc, 0, ctypes.c_void_p(b_occ))
            self._set_arg(self.k_perc, 3, ctypes.c_void_p(b_flag))
            self._set_arg(self.k_perc, 4, cL)

            cur_b, nxt_b = b_a, b_b
            iters = 0
            self._chk(self.lib.clFinish(self.queue), "clFinish(pre)")
            t0 = time.perf_counter()

            while iters < max_iters:
                batch = min(check_every, max_iters - iters)
                # Zero flag before the final step of the batch so we know if the batch reached fixed point!
                for step_k in range(batch):
                    if step_k == batch - 1:
                        self._chk(
                            self.lib.clEnqueueWriteBuffer(
                                self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(0),
                                ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(zero), 0, None, None
                            ),
                            "clEnqueueWriteBuffer(zero)",
                        )
                    self._set_arg(self.k_perc, 1, ctypes.c_void_p(cur_b))
                    self._set_arg(self.k_perc, 2, ctypes.c_void_p(nxt_b))
                    self._chk(
                        self.lib.clEnqueueNDRangeKernel(self.queue, self.k_perc, 3, None, gws, lws, 0, None, None),
                        "clEnqueueNDRangeKernel(perc)",
                    )
                    cur_b, nxt_b = nxt_b, cur_b
                    iters += 1

                self._chk(
                    self.lib.clEnqueueReadBuffer(
                        self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(1),
                        ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(flag_host), 0, None, None
                    ),
                    "clEnqueueReadBuffer(flag)",
                )
                if flag_host.value == 0:
                    break

            dt_gpu = time.perf_counter() - t0
            self._chk(
                self.lib.clEnqueueReadBuffer(
                    self.queue, ctypes.c_void_p(cur_b), ctypes.c_uint(1),
                    ctypes.c_size_t(0), ctypes.c_size_t(n_bytes),
                    ctypes.c_void_p(wet.buffer_info()[0]), 0, None, None
                ),
                "clEnqueueReadBuffer(wet)",
            )
            span = 0
            for x in range(L):
                for y in range(L):
                    span |= wet[x * L2 + y * L + (L - 1)]
            return span, iters, wet, dt_gpu
        finally:
            for mem in (b_occ, b_a, b_b, b_flag):
                self.lib.clReleaseMemObject(ctypes.c_void_p(mem))

    def _run_gpu_flood_pass(
        self,
        b_occ: ctypes.c_void_p,
        seed_wet: array.array,
        L: int,
        max_iters: int,
        check_every: int,
        target_z: int,
    ) -> Tuple[array.array, List[int], int, float]:
        import time

        n = L * L * L
        n_bytes = n * 8
        err = ctypes.c_int()
        b_a = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(n_bytes),
            ctypes.c_void_p(seed_wet.buffer_info()[0]), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(pass_a)")
        b_b = self.lib.clCreateBuffer(self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(n_bytes), None, ctypes.byref(err))
        self._chk(err.value, "clCreateBuffer(pass_b)")
        flag_host = ctypes.c_uint32(0)
        b_flag = self.lib.clCreateBuffer(self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(4), None, ctypes.byref(err))
        self._chk(err.value, "clCreateBuffer(pass_flag)")
        hit_init = (ctypes.c_uint32 * 64)(*([0xFFFFFFFF] * 64))
        b_hit = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(64 * 4),
            ctypes.byref(hit_init), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(first_hit)")

        try:
            gx = ((L + 15) // 16) * 16
            gy = ((L + 15) // 16) * 16
            gws = (ctypes.c_size_t * 3)(gx, gy, L)
            lws = (ctypes.c_size_t * 3)(16, 16, 1)
            cL = ctypes.c_int(L)
            cTz = ctypes.c_int(target_z)
            zero = ctypes.c_uint32(0)

            self._set_arg(self.k_perc_tort, 0, ctypes.c_void_p(b_occ))
            self._set_arg(self.k_perc_tort, 3, ctypes.c_void_p(b_flag))
            self._set_arg(self.k_perc_tort, 4, ctypes.c_void_p(b_hit))
            self._set_arg(self.k_perc_tort, 5, cL)
            self._set_arg(self.k_perc_tort, 7, cTz)

            cur_b, nxt_b = b_a, b_b
            iters = 0
            self._chk(self.lib.clFinish(self.queue), "clFinish(pre_pass)")
            t0 = time.perf_counter()

            while iters < max_iters:
                batch = min(check_every, max_iters - iters)
                for step_k in range(batch):
                    step_idx = iters + 1
                    if step_k == batch - 1:
                        self._chk(
                            self.lib.clEnqueueWriteBuffer(
                                self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(0),
                                ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(zero), 0, None, None
                            ),
                            "clEnqueueWriteBuffer(zero)",
                        )
                    self._set_arg(self.k_perc_tort, 1, ctypes.c_void_p(cur_b))
                    self._set_arg(self.k_perc_tort, 2, ctypes.c_void_p(nxt_b))
                    self._set_arg(self.k_perc_tort, 6, ctypes.c_int(step_idx))
                    self._chk(
                        self.lib.clEnqueueNDRangeKernel(self.queue, self.k_perc_tort, 3, None, gws, lws, 0, None, None),
                        "clEnqueueNDRangeKernel(perc_tort)",
                    )
                    cur_b, nxt_b = nxt_b, cur_b
                    iters += 1
                self._chk(
                    self.lib.clEnqueueReadBuffer(
                        self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(1),
                        ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(flag_host), 0, None, None
                    ),
                    "clEnqueueReadBuffer(flag)",
                )
                if flag_host.value == 0:
                    break

            dt_gpu = time.perf_counter() - t0
            out_wet = _zeros_u64(n)
            self._chk(
                self.lib.clEnqueueReadBuffer(
                    self.queue, ctypes.c_void_p(cur_b), ctypes.c_uint(1),
                    ctypes.c_size_t(0), ctypes.c_size_t(n_bytes),
                    ctypes.c_void_p(out_wet.buffer_info()[0]), 0, None, None
                ),
                "clEnqueueReadBuffer(pass_wet)",
            )
            hit_out = (ctypes.c_uint32 * 64)()
            self._chk(
                self.lib.clEnqueueReadBuffer(
                    self.queue, ctypes.c_void_p(b_hit), ctypes.c_uint(1),
                    ctypes.c_size_t(0), ctypes.c_size_t(64 * 4),
                    ctypes.byref(hit_out), 0, None, None
                ),
                "clEnqueueReadBuffer(first_hit)",
            )
            steps = [int(hit_out[r]) if hit_out[r] != 0xFFFFFFFF else -1 for r in range(64)]
            return out_wet, steps, iters, dt_gpu
        finally:
            for mem in (b_a, b_b, b_flag, b_hit):
                self.lib.clReleaseMemObject(ctypes.c_void_p(mem))

    def _run_gpu_flood_inplace_pass(
        self,
        b_occ: ctypes.c_void_p,
        seed_wet: array.array,
        L: int,
        max_iters: int,
        check_every: int,
    ) -> Tuple[array.array, int, float]:
        """In-place 4x-SLM-relaxed fixed-point pass (for Pass 2 `wet_up` where only reachability matters)."""
        n = L * L * L
        n_bytes = n * 8
        err = ctypes.c_int()
        b_wet = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(n_bytes),
            ctypes.c_void_p(seed_wet.buffer_info()[0]), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(inplace_wet)")
        flag_host = ctypes.c_uint32(0)
        b_flag = self.lib.clCreateBuffer(self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(4), None, ctypes.byref(err))
        self._chk(err.value, "clCreateBuffer(inplace_flag)")

        try:
            gz = ((L + 15) // 16) * 16
            gy = ((L + 15) // 16) * 16
            gws = (ctypes.c_size_t * 3)(gz, gy, L)
            lws = (ctypes.c_size_t * 3)(16, 16, 1)
            cL = ctypes.c_int(L)
            zero = ctypes.c_uint32(0)

            self._set_arg(self.k_perc_inplace, 0, ctypes.c_void_p(b_occ))
            self._set_arg(self.k_perc_inplace, 1, ctypes.c_void_p(b_wet))
            self._set_arg(self.k_perc_inplace, 2, ctypes.c_void_p(b_flag))
            self._set_arg(self.k_perc_inplace, 3, cL)

            iters = 0
            self._chk(self.lib.clFinish(self.queue), "clFinish(pre_inplace)")
            t0 = time.perf_counter()

            while iters < max_iters:
                batch = min(check_every, max_iters - iters)
                for step_k in range(batch):
                    if step_k == batch - 1:
                        self._chk(
                            self.lib.clEnqueueWriteBuffer(
                                self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(0),
                                ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(zero), 0, None, None
                            ),
                            "clEnqueueWriteBuffer(zero)",
                        )
                    self._chk(
                        self.lib.clEnqueueNDRangeKernel(self.queue, self.k_perc_inplace, 3, None, gws, lws, 0, None, None),
                        "clEnqueueNDRangeKernel(perc_inplace)",
                    )
                    iters += 1
                self._chk(
                    self.lib.clEnqueueReadBuffer(
                        self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(1),
                        ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(flag_host), 0, None, None
                    ),
                    "clEnqueueReadBuffer(flag)",
                )
                if flag_host.value == 0:
                    break

            dt_gpu = time.perf_counter() - t0
            out_wet = _zeros_u64(n)
            self._chk(
                self.lib.clEnqueueReadBuffer(
                    self.queue, ctypes.c_void_p(b_wet), ctypes.c_uint(1),
                    ctypes.c_size_t(0), ctypes.c_size_t(n_bytes),
                    ctypes.c_void_p(out_wet.buffer_info()[0]), 0, None, None
                ),
                "clEnqueueReadBuffer(inplace_wet)",
            )
            return out_wet, iters, dt_gpu
        finally:
            for mem in (b_wet, b_flag):
                self.lib.clReleaseMemObject(ctypes.c_void_p(mem))

    def percolation_porous_metrics(
        self,
        occ: array.array,
        L: int,
        cpu_counter: C99BitSliceBackend,
        max_iters: int = 4096,
        check_every: int = 16,
    ) -> dict:
        """GPU 64-replica 3D porous-media analyzer (geodesic tortuosity + effective/dead/isolated porosity),
        bit-for-bit identical to `C99BitSliceBackend.percolation_porous_metrics`!"""
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        if L < 2:
            tot_list = [1 if (occ[0] & (1 << r)) else 0 for r in range(64)]
            zeros64 = [0] * 64
            return {
                "span_mask": 0,
                "min_steps": [-1] * 64,
                "tortuosity": [float("inf")] * 64,
                "tot_open": tot_list,
                "eff_open": list(zeros64),
                "dead_open": list(zeros64),
                "iso_open": list(tot_list),
                "phi_tot": [float(v) for v in tot_list],
                "phi_eff": [0.0] * 64,
                "phi_dead": [0.0] * 64,
                "phi_iso": [float(v) for v in tot_list],
                "gpu_time_s": 0.0,
                "iters": (0, 0),
            }
        n = L * L * L
        L2 = L * L
        err = ctypes.c_int()
        b_occ = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(4 | 32), ctypes.c_size_t(n * 8),
            ctypes.c_void_p(occ.buffer_info()[0]), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(occ_porous)")
        try:
            seed_down = _zeros_u64(n)
            seed_up = _zeros_u64(n)
            for x in range(L):
                for y in range(L):
                    idx0 = x * L2 + y * L
                    seed_down[idx0] = occ[idx0]
                    seed_up[idx0 + (L - 1)] = occ[idx0 + (L - 1)]

            wet_down, min_steps, it_dn, dt_dn = self._run_gpu_flood_pass(
                b_occ, seed_down, L, max_iters, check_every, target_z=L - 1
            )
            wet_up, it_up, dt_up = self._run_gpu_flood_inplace_pass(
                b_occ, seed_up, L, max_iters, max(4, check_every // 2)
            )
            span = 0
            for x in range(L):
                for y in range(L):
                    span |= wet_down[x * L2 + y * L + (L - 1)]
            tot_list, eff_list, dead_list = cpu_counter.count_porous_masks(occ, wet_down, wet_up)
            iso_list = [tot_list[r] - eff_list[r] - dead_list[r] for r in range(64)]
            tort_list = [s / float(L - 1) if s > 0 else float("inf") for s in min_steps]
            return {
                "span_mask": span,
                "min_steps": min_steps,
                "tortuosity": tort_list,
                "tot_open": tot_list,
                "eff_open": eff_list,
                "dead_open": dead_list,
                "iso_open": iso_list,
                "phi_tot": [v / n for v in tot_list],
                "phi_eff": [v / n for v in eff_list],
                "phi_dead": [v / n for v in dead_list],
                "phi_iso": [v / n for v in iso_list],
                "gpu_time_s": dt_dn + dt_up,
                "iters": (it_dn, it_up),
            }
        finally:
            self.lib.clReleaseMemObject(ctypes.c_void_p(b_occ))

    def percolation_sws579_11(
        self,
        occ: array.array,
        L: int,
        active_mask: int = 0xFFFFFFFFFFFFFFFF,
        max_ticks: int = 20480,
        check_every: int = 32,
    ) -> dict:
        """GPU OpenCL 1.2 strictly convex wall-safe 2-ring bit-sliced Euclidean Chamfer (`sws_579_11`).

        100% bit-exact match with `C99BitSliceBackend.percolation_sws579_11` & pure-Python (`0` diffs!),
        using 12 separate GPU ring buffers initialized directly in VRAM (`0` 192-MB host copy!),
        unit-stride Z coalescing, exact wavefront bound `z_limit = min(L - 1, t // 5)`, and dynamic
        `remaining_mask` dropping finished threshold lanes between batches!"""
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        n = L * L * L
        n_bytes = n * 8
        act = int(active_mask) & 0xFFFFFFFFFFFFFFFF
        if L < 2 or act == 0:
            return {
                "span_mask": 0,
                "min_ticks": [-1] * 64,
                "tortuosity": [float("inf")] * 64,
                "ticks_run": 0,
                "compute_ms": 0.0,
                "ram_mb": round(12 * n_bytes / (1024.0 * 1024.0), 2),
                "sws_backend": "gpu",
            }

        err = ctypes.c_int()
        b_occ = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(4 | 32), ctypes.c_size_t(n_bytes),
            ctypes.c_void_p(occ.buffer_info()[0]), ctypes.byref(err),
        )
        self._chk(err.value, "clCreateBuffer(sws_occ)")
        RING = 12
        b_ring: List[int] = []
        b_flag = None
        b_hit = None
        try:
            zero_u64 = ctypes.c_uint64(0)
            for k in range(RING):
                bk = self.lib.clCreateBuffer(
                    self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(n_bytes), None, ctypes.byref(err)
                )
                self._chk(err.value, f"clCreateBuffer(sws_ring[{k}])")
                b_ring.append(bk)
                self._chk(
                    self.lib.clEnqueueFillBuffer(
                        self.queue, ctypes.c_void_p(bk), ctypes.byref(zero_u64),
                        ctypes.c_size_t(8), ctypes.c_size_t(0), ctypes.c_size_t(n_bytes),
                        0, None, None,
                    ),
                    f"clEnqueueFillBuffer(sws_ring[{k}])",
                )

            b_flag = self.lib.clCreateBuffer(self.ctx, ctypes.c_ulong(1), ctypes.c_size_t(4), None, ctypes.byref(err))
            self._chk(err.value, "clCreateBuffer(sws_flag)")
            hit_init = (ctypes.c_uint32 * 64)(*([0xFFFFFFFF] * 64))
            b_hit = self.lib.clCreateBuffer(
                self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(64 * 4),
                ctypes.byref(hit_init), ctypes.byref(err),
            )
            self._chk(err.value, "clCreateBuffer(sws_hit)")

            # Seed z = 0 directly on GPU into ring[0]
            self._set_arg(self.k_sws_seed, 0, ctypes.c_void_p(b_occ))
            self._set_arg(self.k_sws_seed, 1, ctypes.c_void_p(b_ring[0]))
            self._set_arg(self.k_sws_seed, 2, ctypes.c_uint64(act))
            self._set_arg(self.k_sws_seed, 3, ctypes.c_int(L))
            seed_gws = (ctypes.c_size_t * 2)(L, L)
            self._chk(
                self.lib.clEnqueueNDRangeKernel(self.queue, self.k_sws_seed, 2, None, seed_gws, None, 0, None, None),
                "clEnqueueNDRangeKernel(sws_seed)",
            )

            # Bind invariant kernel args
            self._set_arg(self.k_sws_step, 0, ctypes.c_void_p(b_occ))
            self._set_arg(self.k_sws_step, 7, ctypes.c_void_p(b_flag))
            self._set_arg(self.k_sws_step, 8, ctypes.c_void_p(b_hit))
            self._set_arg(self.k_sws_step, 10, ctypes.c_int(L))

            gy = ((L + 15) // 16) * 16
            lws = (ctypes.c_size_t * 3)(16, 16, 1)
            zero_u32 = ctypes.c_uint32(0)
            flag_host = ctypes.c_uint32(0)
            hit_out = (ctypes.c_uint32 * 64)()

            self._chk(self.lib.clFinish(self.queue), "clFinish(sws_pre)")
            t0 = time.perf_counter()

            seen_bottom = 0
            ticks_run = 0
            quiet_streak = 0
            eff_check = max(16, int(check_every))

            while ticks_run < max_ticks:
                remaining = act & (~seen_bottom)
                if remaining == 0:
                    break
                batch = min(eff_check, max_ticks - ticks_run)
                reset_at = max(0, batch - 11)
                self._set_arg(self.k_sws_step, 9, ctypes.c_uint64(remaining))

                for step_k in range(batch):
                    t = ticks_run + 1
                    if step_k == reset_at:
                        self._chk(
                            self.lib.clEnqueueWriteBuffer(
                                self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(0),
                                ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(zero_u32), 0, None, None,
                            ),
                            "clEnqueueWriteBuffer(sws_zero)",
                        )
                    slot_cur = (t - 1) % RING
                    slot_nxt = t % RING
                    flags = 0
                    slot_pf = slot_cur
                    slot_pe = slot_cur
                    slot_pc = slot_cur
                    slot_pk = slot_cur
                    if t >= 5:
                        flags |= 1
                        slot_pf = (t - 5) % RING
                    if t >= 7:
                        flags |= 2
                        slot_pe = (t - 7) % RING
                    if t >= 9:
                        flags |= 4
                        slot_pc = (t - 9) % RING
                    if t >= 11:
                        flags |= 8
                        slot_pk = (t - 11) % RING

                    z_lim = min(L - 1, t // 5)
                    gz = (((z_lim + 1) + 15) // 16) * 16
                    gws = (ctypes.c_size_t * 3)(gz, gy, L)

                    self._set_arg(self.k_sws_step, 1, ctypes.c_void_p(b_ring[slot_cur]))
                    self._set_arg(self.k_sws_step, 2, ctypes.c_void_p(b_ring[slot_nxt]))
                    self._set_arg(self.k_sws_step, 3, ctypes.c_void_p(b_ring[slot_pf]))
                    self._set_arg(self.k_sws_step, 4, ctypes.c_void_p(b_ring[slot_pe]))
                    self._set_arg(self.k_sws_step, 5, ctypes.c_void_p(b_ring[slot_pc]))
                    self._set_arg(self.k_sws_step, 6, ctypes.c_void_p(b_ring[slot_pk]))
                    self._set_arg(self.k_sws_step, 11, ctypes.c_int(z_lim))
                    self._set_arg(self.k_sws_step, 12, ctypes.c_int(t))
                    self._set_arg(self.k_sws_step, 13, ctypes.c_uint32(flags))

                    self._chk(
                        self.lib.clEnqueueNDRangeKernel(self.queue, self.k_sws_step, 3, None, gws, lws, 0, None, None),
                        "clEnqueueNDRangeKernel(sws_step)",
                    )
                    ticks_run = t

                self._chk(
                    self.lib.clEnqueueReadBuffer(
                        self.queue, ctypes.c_void_p(b_flag), ctypes.c_uint(0),
                        ctypes.c_size_t(0), ctypes.c_size_t(4), ctypes.byref(flag_host), 0, None, None,
                    ),
                    "clEnqueueReadBuffer(sws_flag)",
                )
                self._chk(
                    self.lib.clEnqueueReadBuffer(
                        self.queue, ctypes.c_void_p(b_hit), ctypes.c_uint(1),
                        ctypes.c_size_t(0), ctypes.c_size_t(64 * 4), ctypes.byref(hit_out), 0, None, None,
                    ),
                    "clEnqueueReadBuffer(sws_hit)",
                )
                for r in range(64):
                    if hit_out[r] != 0xFFFFFFFF:
                        seen_bottom |= (1 << r)

                if (act & (~seen_bottom)) == 0:
                    break
                if flag_host.value == 0:
                    quiet_streak += min(batch, 11)
                    if quiet_streak >= 11:
                        break
                else:
                    quiet_streak = 0

            dt_ms = (time.perf_counter() - t0) * 1000.0
            min_ticks = [int(hit_out[r]) if hit_out[r] != 0xFFFFFFFF else -1 for r in range(64)]
            denom = 5.0 * float(L - 1)
            tau_list = [(mt / denom) if mt > 0 else float("inf") for mt in min_ticks]
            return {
                "span_mask": seen_bottom,
                "min_ticks": min_ticks,
                "tortuosity": tau_list,
                "ticks_run": ticks_run,
                "compute_ms": dt_ms,
                "ram_mb": round(RING * n_bytes / (1024.0 * 1024.0), 2),
                "sws_backend": "gpu",
            }
        finally:
            self.lib.clReleaseMemObject(ctypes.c_void_p(b_occ))
            for bk in b_ring:
                self.lib.clReleaseMemObject(ctypes.c_void_p(bk))
            if b_flag is not None:
                self.lib.clReleaseMemObject(ctypes.c_void_p(b_flag))
            if b_hit is not None:
                self.lib.clReleaseMemObject(ctypes.c_void_p(b_hit))

    def ising_stream_spectrum(
        self,
        spins: array.array,
        L: int,
        n_steps: int,
        sweeps_per_step: int,
        beta: float,
        seed: int,
        cpu_projector: C99BitSliceBackend,
        n_rep: int = 8,
        harmonics: Tuple[int, ...] = (1, 2, 3, 4),
    ) -> Tuple[dict, float, float]:
        """Keep `spins` resident on GPU across `n_steps`, streaming exact O(L) 3-direction plane projections
        in kilobytes of RAM (ZERO 4D volume storage!) and returning `S(k, w)` power spectra."""
        import time

        n_bytes = len(spins) * 8
        err = ctypes.c_int()
        host_ptr = ctypes.c_void_p(spins.buffer_info()[0])
        buf = self.lib.clCreateBuffer(
            self.ctx, ctypes.c_ulong(1 | 32), ctypes.c_size_t(n_bytes), host_ptr, ctypes.byref(err)
        )
        self._chk(err.value, "clCreateBuffer(stream_spins)")
        spec = StreamingStructureFactor3D(L=L, n_steps=n_steps, n_rep=n_rep, harmonics=harmonics)
        t_gpu_tot = 0.0
        t_proj_tot = 0.0
        try:
            p4 = ctypes.c_uint32(int(round(math.exp(-4.0 * beta) * 65536.0)))
            p8 = ctypes.c_uint32(int(round(math.exp(-8.0 * beta) * 65536.0)))
            p12 = ctypes.c_uint32(int(round(math.exp(-12.0 * beta) * 65536.0)))
            cL = ctypes.c_int(L)
            gz = (((L // 2) + 7) // 8) * 8
            gy = ((L + 15) // 16) * 16
            gws = (ctypes.c_size_t * 3)(gz, gy, L)
            lws = (ctypes.c_size_t * 3)(8, 16, 1)

            self._set_arg(self.k_ising, 0, ctypes.c_void_p(buf))
            self._set_arg(self.k_ising, 1, cL)
            self._set_arg(self.k_ising, 3, p4)
            self._set_arg(self.k_ising, 4, p8)
            self._set_arg(self.k_ising, 5, p12)

            sw_global = 0
            for t in range(n_steps):
                t0 = time.perf_counter()
                for _ in range(sweeps_per_step):
                    for par in range(2):
                        salt = (seed ^ (((sw_global * 2 + par + 1) * 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                        self._set_arg(self.k_ising, 2, ctypes.c_int(par))
                        self._set_arg(self.k_ising, 6, ctypes.c_uint64(salt))
                        self._chk(
                            self.lib.clEnqueueNDRangeKernel(self.queue, self.k_ising, 3, None, gws, lws, 0, None, None),
                            "clEnqueueNDRangeKernel(stream_ising)",
                        )
                    sw_global += 1
                self._chk(
                    self.lib.clEnqueueReadBuffer(
                        self.queue, ctypes.c_void_p(buf), ctypes.c_uint(1),
                        ctypes.c_size_t(0), ctypes.c_size_t(n_bytes), host_ptr, 0, None, None
                    ),
                    "clEnqueueReadBuffer(stream_spins)",
                )
                t_gpu_tot += time.perf_counter() - t0

                t1 = time.perf_counter()
                p100, p110, p111 = cpu_projector.project_planes_3dirs(spins, L, n_rep=n_rep, signed_spin=True)
                spec.ingest_planes(t, p100, p110, p111)
                t_proj_tot += time.perf_counter() - t1

            return spec.finalize(), t_gpu_tot, t_proj_tot
        finally:
            self.lib.clReleaseMemObject(ctypes.c_void_p(buf))


class StreamingStructureFactor3D:
    """Memory-O(T * M * n_rep) exact 3+1D dynamic structure factor S(k, w) along (1,0,0), (1,1,0), (1,1,1).

    Transferred from OPT-33 (`sim/large_scale_vacuum_3d.py`): because `exp(-i 2pi m (k.r)/L)`
    depends only on the 1D plane coordinate `s = (k.r) mod L`, summing the 3D field onto L planes
    computes the EXACT 3D spatial Fourier coefficient in kilobytes of RAM instead of multi-GB 4D arrays!
    Pure Python stdlib (ZERO NumPy/SciPy dependencies!).
    """

    DIRS = ("(1,0,0)", "(1,1,0)", "(1,1,1)")
    KNORMS = (1.0, math.sqrt(2.0), math.sqrt(3.0))

    def __init__(
        self, L: int, n_steps: int, n_rep: int = 8, harmonics: Tuple[int, ...] = (1, 2, 3, 4)
    ) -> None:
        self.L = L
        self.n_steps = n_steps
        self.n_rep = n_rep
        self.harmonics = harmonics
        n_m = len(harmonics)
        # Precompute spatial basis cos/sin tables: basis_re[mi][s], basis_im[mi][s]
        self._cos = [
            [math.cos(-2.0 * math.pi * m * s / L) for s in range(L)]
            for m in harmonics
        ]
        self._sin = [
            [math.sin(-2.0 * math.pi * m * s / L) for s in range(L)]
            for m in harmonics
        ]
        # Store only compact complex time-series: [dir][mi][r][t] as (re, im) floats
        self._re = [[[[0.0] * n_steps for _ in range(n_rep)] for _ in range(n_m)] for _ in range(3)]
        self._im = [[[[0.0] * n_steps for _ in range(n_rep)] for _ in range(n_m)] for _ in range(3)]

    @property
    def storage_bytes(self) -> int:
        """Exact memory footprint of stored 3+1D trajectories (bytes, float64 Re+Im)."""
        return 3 * len(self.harmonics) * self.n_rep * self.n_steps * 16

    def ingest_planes(
        self, t: int, p100: array.array, p110: array.array, p111: array.array
    ) -> None:
        L = self.L
        planes = (p100, p110, p111)
        for di, p_arr in enumerate(planes):
            for r in range(self.n_rep):
                off = r * L
                for mi in range(len(self.harmonics)):
                    c_tab = self._cos[mi]
                    s_tab = self._sin[mi]
                    acc_re = 0.0
                    acc_im = 0.0
                    for s in range(L):
                        v = p_arr[off + s]
                        acc_re += v * c_tab[s]
                        acc_im += v * s_tab[s]
                    self._re[di][mi][r][t] = acc_re
                    self._im[di][mi][r][t] = acc_im

    def finalize(self) -> dict:
        """Compute replica-averaged S(k, w) over w in [0, pi], returning exact peak/RMS frequency
        and raw spectrum for each (dir_name, harmonic m)."""
        T = self.n_steps
        n_w = T // 2 + 1
        w_vals = [2.0 * math.pi * wi / T for wi in range(n_w)]
        # Temporal DFT basis
        t_cos = [[math.cos(-2.0 * math.pi * wi * t / T) for t in range(T)] for wi in range(n_w)]
        t_sin = [[math.sin(-2.0 * math.pi * wi * t / T) for t in range(T)] for wi in range(n_w)]
        norm = float(self.L ** 3) * float(T)

        results = {}
        for di, dname in enumerate(self.DIRS):
            for mi, m in enumerate(self.harmonics):
                kmag = 2.0 * math.pi * m * self.KNORMS[di] / float(self.L)
                spec = [0.0] * n_w
                for r in range(self.n_rep):
                    sr = self._re[di][mi][r]
                    si = self._im[di][mi][r]
                    for wi in range(n_w):
                        tc = t_cos[wi]
                        ts = t_sin[wi]
                        re_tot = 0.0
                        im_tot = 0.0
                        for t in range(T):
                            re_tot += sr[t] * tc[t] - si[t] * ts[t]
                            im_tot += sr[t] * ts[t] + si[t] * tc[t]
                        spec[wi] += (re_tot * re_tot + im_tot * im_tot) / norm
                inv_r = 1.0 / float(self.n_rep)
                spec = [v * inv_r for v in spec]
                tot_pow = sum(spec)
                peak_i = max(range(n_w), key=lambda wi: spec[wi])
                w_rms = math.sqrt(sum((w_vals[wi] ** 2) * spec[wi] for wi in range(n_w)) / max(1e-18, tot_pow))
                results[(dname, m)] = {
                    "k": kmag,
                    "w_peak": w_vals[peak_i],
                    "w_rms": w_rms,
                    "s0": spec[0],
                    "power": tot_pow,
                    "spectrum": spec,
                }
        return results


# ===========================================================================
# 64-Threshold 3D Micro-CT Volume Loader, Bit-Packer & Sensitivity Analyzer
# ===========================================================================

_NPY_DTYPE_MAP = {
    "|u1": ("B", None),
    "<u1": ("B", None),
    ">u1": ("B", None),
    "u1": ("B", None),
    "<u2": ("H", "little"),
    ">u2": ("H", "big"),
    "u2": ("H", sys.byteorder),
    "<f4": ("f", "little"),
    ">f4": ("f", "big"),
    "f4": ("f", sys.byteorder),
}

_RAW_DTYPE_MAP = {
    "uint8": ("B", "|u1"),
    "u1": ("B", "|u1"),
    "uint16": ("H", "<u2"),
    "u2": ("H", "<u2"),
    "float32": ("f", "<f4"),
    "f4": ("f", "<f4"),
}


def save_npy_3d(
    path: Union[str, Path],
    volume: Union[array.array, bytes, bytearray],
    shape: Tuple[int, int, int],
    dtype: Optional[str] = None,
) -> Path:
    """Pure-stdlib NumPy `.npy` v1.0 writer (supports `uint8`, `uint16`, `float32`, ZERO NumPy needed)."""
    p = Path(path)
    if isinstance(volume, array.array):
        tc = volume.typecode
        descr = {"B": "|u1", "H": "<u2", "f": "<f4"}.get(tc)
        if descr is None:
            raise TypeError(f"Unsupported array typecode {tc!r} for save_npy_3d")
        raw = volume.tobytes()
    else:
        if dtype is None or dtype not in _RAW_DTYPE_MAP:
            raise ValueError(f"dtype must be one of {sorted(_RAW_DTYPE_MAP)} when writing bytes")
        _, descr = _RAW_DTYPE_MAP[dtype]
        raw = bytes(volume)
    hdr_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {tuple(int(s) for s in shape)}, }}"
    hdr_bytes = hdr_dict.encode("latin1")
    # Pad header so magic(6) + ver(2) + hdr_len(2) + hdr_bytes + '\n' is a multiple of 64 bytes
    pad_len = 64 - ((10 + len(hdr_bytes) + 1) % 64)
    if pad_len == 64:
        pad_len = 0
    header = hdr_bytes + (b" " * pad_len) + b"\n"
    p.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw)
    return p


_TIFF_TYPE_FMT: Dict[int, Tuple[str, int]] = {
    1: ("B", 1),   # BYTE
    2: ("B", 1),   # ASCII
    3: ("H", 2),   # SHORT
    4: ("I", 4),   # LONG
    5: ("II", 8),  # RATIONAL
    6: ("b", 1),   # SBYTE
    7: ("B", 1),   # UNDEFINED
    8: ("h", 2),   # SSHORT
    9: ("i", 4),   # SLONG
    11: ("f", 4),  # FLOAT
    12: ("d", 8),  # DOUBLE
    16: ("Q", 8),  # LONG8 (BigTIFF)
    17: ("q", 8),  # SLONG8 (BigTIFF)
    18: ("Q", 8),  # IFD8 (BigTIFF)
}


def _tiff_decompress_packbits(src: bytes) -> bytes:
    """Decode TIFF PackBits (compression=32773) strip bytes."""
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        hdr = src[i]
        i += 1
        if hdr <= 127:
            cnt = hdr + 1
            out.extend(src[i : i + cnt])
            i += cnt
        elif hdr != 128:
            cnt = 257 - hdr
            if i < n:
                out.extend(src[i : i + 1] * cnt)
                i += 1
    return bytes(out)


def _tiff_decompress_lzw(src: bytes) -> bytes:
    """Decode TIFF 6.0 MSB-first LZW (compression=5, early-change) strip bytes in pure stdlib."""
    CLEAR_CODE = 256
    EOI_CODE = 257
    bit_buf = 0
    bit_cnt = 0
    pos = 0
    n = len(src)
    code_size = 9

    def read_code() -> int:
        nonlocal bit_buf, bit_cnt, pos
        while bit_cnt < code_size:
            if pos >= n:
                return EOI_CODE
            bit_buf = (bit_buf << 8) | src[pos]
            pos += 1
            bit_cnt += 8
        bit_cnt -= code_size
        val = (bit_buf >> bit_cnt) & ((1 << code_size) - 1)
        return val

    table: List[bytes] = [bytes([b]) for b in range(256)] + [b"", b""]
    out = bytearray()
    prev: Optional[bytes] = None
    while True:
        code = read_code()
        if code == EOI_CODE:
            break
        if code == CLEAR_CODE:
            table = [bytes([b]) for b in range(256)] + [b"", b""]
            code_size = 9
            prev = None
            continue
        if code < len(table):
            entry = table[code]
        elif code == len(table) and prev is not None:
            entry = prev + prev[:1]
        else:
            raise ValueError(f"Corrupt TIFF LZW stream: invalid code {code} (table len {len(table)})")
        out.extend(entry)
        if prev is not None and len(table) < 4096:
            table.append(prev + entry[:1])
            tlen = len(table)
            if tlen == 511:
                code_size = 10
            elif tlen == 1023:
                code_size = 11
            elif tlen == 2047:
                code_size = 12
        prev = entry
    return bytes(out)


def _tiff_undo_horizontal_predictor(raw: bytearray, width: int, height: int, bps: int, endian: str) -> bytearray:
    """Undo TIFF Predictor=2 horizontal differencing (8-bit or 16-bit grayscale)."""
    if bps == 8:
        for y in range(height):
            base = y * width
            acc = raw[base]
            for x in range(1, width):
                acc = (acc + raw[base + x]) & 0xFF
                raw[base + x] = acc
        return raw
    if bps == 16:
        fmt = f"{endian}H"
        for y in range(height):
            base = y * width * 2
            acc = struct.unpack_from(fmt, raw, base)[0]
            for x in range(1, width):
                off = base + x * 2
                acc = (acc + struct.unpack_from(fmt, raw, off)[0]) & 0xFFFF
                struct.pack_into(fmt, raw, off, acc)
        return raw
    raise ValueError(f"Unsupported TIFF Predictor=2 with BitsPerSample={bps}")


def _tiff_decode_strip(raw_bytes: bytes, comp: int) -> bytes:
    if comp == 1:
        return raw_bytes
    if comp in (8, 32946):
        return zlib.decompress(raw_bytes)
    if comp == 32773:
        return _tiff_decompress_packbits(raw_bytes)
    if comp == 5:
        return _tiff_decompress_lzw(raw_bytes)
    raise ValueError(
        f"Unsupported TIFF compression={comp} (supported in pure stdlib: "
        "1=Uncompressed, 5=LZW, 8/32946=DEFLATE, 32773=PackBits)."
    )


def _parse_tiff_ifds(data: bytes) -> Tuple[str, List[Dict[int, Tuple[object, ...]]]]:
    """Parse all IFDs from a Classic TIFF (magic 42) or BigTIFF (magic 43) byte buffer."""
    if len(data) < 8:
        raise ValueError("TIFF file too short (< 8 bytes)")
    bom = data[:2]
    if bom == b"II":
        endian = "<"
    elif bom == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Invalid TIFF byte-order mark: {bom!r}")

    magic = struct.unpack_from(f"{endian}H", data, 2)[0]
    if magic == 42:
        is_big = False
        ifd_off = struct.unpack_from(f"{endian}I", data, 4)[0]
    elif magic == 43:
        is_big = True
        off_sz, zero_pad = struct.unpack_from(f"{endian}HH", data, 4)
        if off_sz != 8 or zero_pad != 0:
            raise ValueError(f"Unsupported BigTIFF header parameters: offset_size={off_sz}, pad={zero_pad}")
        ifd_off = struct.unpack_from(f"{endian}Q", data, 8)[0]
    else:
        raise ValueError(f"Unsupported TIFF magic number: {magic}")

    ifds: List[Dict[int, Tuple[object, ...]]] = []
    seen_offsets: set[int] = set()
    while ifd_off != 0:
        if ifd_off in seen_offsets or ifd_off >= len(data):
            raise ValueError(f"Invalid or cyclic TIFF IFD offset: {ifd_off}")
        seen_offsets.add(ifd_off)
        if is_big:
            n_entries = struct.unpack_from(f"{endian}Q", data, ifd_off)[0]
            pos = ifd_off + 8
            entry_sz = 20
            inline_max = 8
        else:
            n_entries = struct.unpack_from(f"{endian}H", data, ifd_off)[0]
            pos = ifd_off + 2
            entry_sz = 12
            inline_max = 4

        tags: Dict[int, Tuple[object, ...]] = {}
        for _ in range(n_entries):
            if is_big:
                tag, typ, cnt = struct.unpack_from(f"{endian}HHQ", data, pos)
                val_raw = data[pos + 12 : pos + 20]
            else:
                tag, typ, cnt = struct.unpack_from(f"{endian}HHI", data, pos)
                val_raw = data[pos + 8 : pos + 12]
            pos += entry_sz

            if typ not in _TIFF_TYPE_FMT:
                continue
            fmt_ch, unit_sz = _TIFF_TYPE_FMT[typ]
            total_bytes = cnt * unit_sz
            if total_bytes <= inline_max:
                buf = val_raw[:total_bytes]
            else:
                val_off = struct.unpack_from(f"{endian}{'Q' if is_big else 'I'}", val_raw, 0)[0]
                if val_off + total_bytes > len(data):
                    raise ValueError(f"TIFF tag {tag} offset {val_off}+{total_bytes} out of bounds")
                buf = data[val_off : val_off + total_bytes]

            if typ == 2:  # ASCII string
                tags[tag] = (buf.rstrip(b"\x00").decode("latin1", errors="replace"),)
            elif typ == 5:  # RATIONAL
                vals = struct.unpack(f"{endian}{2 * cnt}I", buf)
                tags[tag] = tuple((vals[2 * k], vals[2 * k + 1]) for k in range(cnt))
            else:
                tags[tag] = struct.unpack(f"{endian}{cnt}{fmt_ch}", buf)

        ifds.append(tags)
        ifd_off = struct.unpack_from(f"{endian}{'Q' if is_big else 'I'}", data, pos)[0]

    return endian, ifds


def load_tiff_3d(path: Union[str, Path]) -> Tuple[array.array, Tuple[int, int, int]]:
    """Pure-stdlib 3D / multi-page TIFF grayscale loader (`struct` + `zlib`, ZERO pip dependencies!).

    Supports Classic TIFF & BigTIFF, little/big-endian, multi-page 3D stacks AND ImageJ single-IFD
    contiguous stacks (`ImageDescription: images=N`), `uint8`/`uint16`/`float32`, single-channel
    grayscale, and compressions `1` (raw), `5` (LZW), `8`/`32946` (DEFLATE), `32773` (PackBits)
    plus `Predictor=2`. Raises a clear `ValueError` for unsupported compressions (e.g. JPEG/ZSTD).

    Returns `(flat_c_order_array, (n_slices, height, width))`."""
    p = Path(path)
    data = p.read_bytes()
    endian, ifds = _parse_tiff_ifds(data)
    if not ifds:
        raise ValueError(f"No IFD pages found in TIFF file: {p}")

    # Inspect first page metadata
    t0 = ifds[0]
    w0 = int(t0[256][0])  # type: ignore[arg-type]
    h0 = int(t0[257][0])  # type: ignore[arg-type]
    bps0 = int(t0[258][0])  # type: ignore[arg-type]
    spp0 = int(t0.get(277, (1,))[0])  # type: ignore[arg-type]
    sfmt0 = int(t0.get(339, (1,))[0])  # type: ignore[arg-type]
    if spp0 != 1:
        raise ValueError(f"Expected single-channel grayscale TIFF (SamplesPerPixel=1), got {spp0} in {p}")
    if bps0 == 8 and sfmt0 == 1:
        tc, bpp = "B", 1
    elif bps0 == 16 and sfmt0 == 1:
        tc, bpp = "H", 2
    elif bps0 == 32 and sfmt0 == 3:
        tc, bpp = "f", 4
    else:
        raise ValueError(
            f"Unsupported TIFF pixel format BitsPerSample={bps0}, SampleFormat={sfmt0} "
            "(supported: uint8, uint16, float32)"
        )

    need_swap = (endian == "<" and sys.byteorder != "little") or (endian == ">" and sys.byteorder != "big")
    slice_nbytes = w0 * h0 * bpp

    # ImageJ contiguous 3D stack fast-path: 1 IFD, uncompressed, ImageDescription lists images=N / slices=N
    if len(ifds) == 1:
        comp0 = int(t0.get(259, (1,))[0])  # type: ignore[arg-type]
        desc0 = str(t0.get(270, ("",))[0])
        m_img = re.search(r"(?:images|slices)\s*=\s*(\d+)", desc0)
        if comp0 == 1 and m_img is not None and int(m_img.group(1)) > 1:
            n_slices = int(m_img.group(1))
            if 273 in t0:
                base_off = int(t0[273][0])  # type: ignore[arg-type]
                tot_bytes = n_slices * slice_nbytes
                if base_off + tot_bytes <= len(data):
                    arr = array.array(tc)
                    arr.frombytes(data[base_off : base_off + tot_bytes])
                    if need_swap and bpp > 1:
                        arr.byteswap()
                    return arr, (n_slices, h0, w0)

    out_bytes = bytearray()
    for page_idx, tags in enumerate(ifds):
        w = int(tags[256][0])  # type: ignore[arg-type]
        h = int(tags[257][0])  # type: ignore[arg-type]
        bps = int(tags[258][0])  # type: ignore[arg-type]
        comp = int(tags.get(259, (1,))[0])  # type: ignore[arg-type]
        spp = int(tags.get(277, (1,))[0])  # type: ignore[arg-type]
        pred = int(tags.get(317, (1,))[0])  # type: ignore[arg-type]
        sfmt = int(tags.get(339, (1,))[0])  # type: ignore[arg-type]
        if (w, h, bps, spp, sfmt) != (w0, h0, bps0, spp0, sfmt0):
            raise ValueError(
                f"Inconsistent TIFF page {page_idx}: expected ({w0}x{h0}, bps={bps0}, spp={spp0}, fmt={sfmt0}), "
                f"got ({w}x{h}, bps={bps}, spp={spp}, fmt={sfmt})"
            )

        if 273 in tags and 279 in tags:
            offsets = [int(v) for v in tags[273]]  # type: ignore[arg-type]
            counts = [int(v) for v in tags[279]]   # type: ignore[arg-type]
            page_buf = bytearray()
            for off, cnt in zip(offsets, counts):
                page_buf.extend(_tiff_decode_strip(data[off : off + cnt], comp))
            if len(page_buf) < slice_nbytes:
                raise ValueError(f"TIFF page {page_idx} decoded {len(page_buf)} bytes < expected {slice_nbytes}")
            if len(page_buf) > slice_nbytes:
                del page_buf[slice_nbytes:]
        elif 324 in tags and 325 in tags:
            tw = int(tags[322][0])  # type: ignore[arg-type]
            th = int(tags[323][0])  # type: ignore[arg-type]
            t_offs = [int(v) for v in tags[324]]  # type: ignore[arg-type]
            t_cnts = [int(v) for v in tags[325]]  # type: ignore[arg-type]
            tiles_x = (w + tw - 1) // tw
            page_buf = bytearray(slice_nbytes)
            for ti, (off, cnt) in enumerate(zip(t_offs, t_cnts)):
                tdec = _tiff_decode_strip(data[off : off + cnt], comp)
                if pred == 2:
                    tdec = bytes(_tiff_undo_horizontal_predictor(bytearray(tdec), tw, th, bps, endian))
                ty = (ti // tiles_x) * th
                tx = (ti % tiles_x) * tw
                copy_w = min(tw, w - tx)
                copy_h = min(th, h - ty)
                for ry in range(copy_h):
                    src_off = ry * tw * bpp
                    dst_off = ((ty + ry) * w + tx) * bpp
                    page_buf[dst_off : dst_off + copy_w * bpp] = tdec[src_off : src_off + copy_w * bpp]
            pred = 1  # already undone per tile
        else:
            raise ValueError(f"TIFF page {page_idx} missing both StripOffsets/ByteCounts and TileOffsets/ByteCounts")

        if pred == 2:
            page_buf = _tiff_undo_horizontal_predictor(page_buf, w, h, bps, endian)
        elif pred != 1:
            raise ValueError(f"Unsupported TIFF Predictor={pred} on page {page_idx}")
        out_bytes.extend(page_buf)

    arr = array.array(tc)
    arr.frombytes(out_bytes)
    if need_swap and bpp > 1:
        arr.byteswap()
    return arr, (len(ifds), h0, w0)


def save_tiff_3d(
    path: Union[str, Path],
    volume: Union[array.array, bytes, bytearray],
    shape: Tuple[int, int, int],
    compression: int = 1,
    dtype: Optional[str] = None,
) -> Path:
    """Pure-stdlib multi-page 3D grayscale TIFF writer (`uint8`/`uint16`/`float32`,
    `compression=1` uncompressed or `compression=8` DEFLATE; also allows writing a custom
    compression tag such as `7` for negative unit tests)."""
    p = Path(path)
    nz, ny, nx = (int(s) for s in shape)
    if isinstance(volume, array.array):
        tc = volume.typecode
        if tc == "B":
            bps, sfmt, bpp = 8, 1, 1
        elif tc == "H":
            bps, sfmt, bpp = 16, 1, 2
        elif tc == "f":
            bps, sfmt, bpp = 32, 3, 4
        else:
            raise TypeError(f"Unsupported array typecode {tc!r} for save_tiff_3d")
        arr = array.array(tc, volume)
        if sys.byteorder != "little" and bpp > 1:
            arr.byteswap()
        raw = arr.tobytes()
    else:
        if dtype is None or dtype not in _RAW_DTYPE_MAP:
            raise ValueError(f"dtype must be one of {sorted(_RAW_DTYPE_MAP)} when writing bytes")
        tc, _ = _RAW_DTYPE_MAP[dtype]
        bps, sfmt, bpp = {"B": (8, 1, 1), "H": (16, 1, 2), "f": (32, 3, 4)}[tc]
        raw = bytes(volume)

    slice_nbytes = ny * nx * bpp
    if len(raw) != nz * slice_nbytes:
        raise ValueError(f"Volume byte length {len(raw)} != {nz}*{ny}*{nx}*{bpp}")

    strips: List[bytes] = []
    for z in range(nz):
        sl = raw[z * slice_nbytes : (z + 1) * slice_nbytes]
        strips.append(zlib.compress(sl, level=6) if compression == 8 else sl)

    # Layout: 8-byte header | all strip payloads | sequential IFDs (each 10 tags = 2 + 120 + 4 = 126 bytes)
    out = bytearray(b"II" + struct.pack("<HI", 42, 0))
    strip_offsets: List[int] = []
    for st in strips:
        strip_offsets.append(len(out))
        out.extend(st)
    if len(out) & 1:
        out.append(0)

    first_ifd_off = len(out)
    struct.pack_into("<I", out, 4, first_ifd_off)

    ifd_size = 2 + 10 * 12 + 4
    for z in range(nz):
        next_off = (first_ifd_off + (z + 1) * ifd_size) if (z + 1 < nz) else 0
        entries = [
            (256, 4, 1, nx),                 # ImageWidth
            (257, 4, 1, ny),                 # ImageLength
            (258, 3, 1, bps),                # BitsPerSample
            (259, 3, 1, int(compression)),   # Compression
            (262, 3, 1, 1),                  # PhotometricInterpretation (BlackIsZero)
            (273, 4, 1, strip_offsets[z]),   # StripOffsets
            (277, 3, 1, 1),                  # SamplesPerPixel
            (278, 4, 1, ny),                 # RowsPerStrip
            (279, 4, 1, len(strips[z])),     # StripByteCounts
            (339, 3, 1, sfmt),               # SampleFormat
        ]
        out.extend(struct.pack("<H", len(entries)))
        for tag, typ, cnt, val in entries:
            if typ == 3:
                out.extend(struct.pack("<HHIHH", tag, typ, cnt, val, 0))
            else:
                out.extend(struct.pack("<HHII", tag, typ, cnt, val))
        out.extend(struct.pack("<I", next_off))

    p.write_bytes(bytes(out))
    return p


def crop_volume_3d(
    volume: array.array,
    shape: Tuple[int, int, int],
    crop_L: int,
    origin: Optional[Tuple[int, int, int]] = None,
) -> Tuple[array.array, Tuple[int, int, int]]:
    """Extract a C-order cubic subvolume `(crop_L, crop_L, crop_L)` from a larger 3D volume
    `(Lx, Ly, Lz)` (defaults to centered crop, pure stdlib, zero NumPy)."""
    lx, ly, lz = (int(s) for s in shape)
    c = int(crop_L)
    if c <= 0 or c > lx or c > ly or c > lz:
        raise ValueError(f"Cannot crop {c}^3 from volume of shape {(lx, ly, lz)}")
    if origin is None:
        ox, oy, oz = (lx - c) // 2, (ly - c) // 2, (lz - c) // 2
    else:
        ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    if ox < 0 or oy < 0 or oz < 0 or ox + c > lx or oy + c > ly or oz + c > lz:
        raise ValueError(f"Crop origin {(ox, oy, oz)} + size {c} exceeds volume shape {(lx, ly, lz)}")
    if (lx, ly, lz) == (c, c, c) and (ox, oy, oz) == (0, 0, 0):
        return volume, (c, c, c)
    out = array.array(volume.typecode)
    stride_x = ly * lz
    for x in range(ox, ox + c):
        base_x = x * stride_x
        for y in range(oy, oy + c):
            start = base_x + y * lz + oz
            out.extend(volume[start : start + c])
    return out, (c, c, c)


def load_volume_3d(
    path: Union[str, Path],
    shape: Optional[Tuple[int, int, int]] = None,
    dtype: Optional[str] = None,
    endian: str = "little",
) -> Tuple[array.array, Tuple[int, int, int]]:
    """Pure-stdlib 3D grayscale micro-CT loader for `.npy` (`uint8`/`uint16`/`float32`),
    multi-page / ImageJ 3D `.tif`/`.tiff` (`struct` + `zlib`, raw/LZW/DEFLATE/PackBits), and
    raw binary stacks (`.raw`/`.bin`/`.vol` with explicit `shape` & `dtype`).

    Returns `(flat_c_order_array, (Lx, Ly, Lz))` with ZERO NumPy dependency!"""
    p = Path(path)
    head = p.read_bytes()[:8]
    sfx = p.suffix.lower()
    if sfx in (".tif", ".tiff") or head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return load_tiff_3d(p)

    data = p.read_bytes()
    if sfx == ".npy" or data[:6] == b"\x93NUMPY":
        if data[:6] != b"\x93NUMPY":
            raise ValueError(f"Invalid .npy magic in {p}")
        major, minor = data[6], data[7]
        if major == 1:
            hdr_len = struct.unpack("<H", data[8:10])[0]
            offset = 10
        elif major in (2, 3):
            hdr_len = struct.unpack("<I", data[8:12])[0]
            offset = 12
        else:
            raise ValueError(f"Unsupported .npy version {major}.{minor}")
        hdr = ast.literal_eval(data[offset : offset + hdr_len].decode("latin1").strip())
        descr = str(hdr["descr"])
        if descr not in _NPY_DTYPE_MAP:
            raise ValueError(f"Unsupported .npy dtype {descr!r} (supported: uint8, uint16, float32)")
        tc, npy_endian = _NPY_DTYPE_MAP[descr]
        vshape = tuple(int(s) for s in hdr["shape"])
        if len(vshape) != 3:
            raise ValueError(f"Expected 3D volume, got shape {vshape}")
        arr = array.array(tc)
        arr.frombytes(data[offset + hdr_len :])
        if npy_endian is not None and npy_endian != sys.byteorder:
            arr.byteswap()
        lx, ly, lz = vshape
        if len(arr) != lx * ly * lz:
            raise ValueError(f"Volume byte count mismatch: got {len(arr)} elems for shape {vshape}")
        if hdr.get("fortran_order", False):
            # Reorder Fortran (x + lx*(y + ly*z)) -> C-order (x*ly*lz + y*lz + z)
            c_arr = array.array(tc, [0]) * len(arr)
            for x in range(lx):
                for y in range(ly):
                    for z in range(lz):
                        c_arr[x * ly * lz + y * lz + z] = arr[x + lx * (y + ly * z)]
            arr = c_arr
        return arr, (lx, ly, lz)

    if shape is None or dtype is None:
        raise ValueError("Raw binary volume stack requires explicit `shape=(Lx,Ly,Lz)` and `dtype` ('uint8'|'uint16'|'float32').")
    if dtype not in _RAW_DTYPE_MAP:
        raise ValueError(f"Unsupported raw dtype {dtype!r} (expected one of {sorted(_RAW_DTYPE_MAP)})")
    tc, _ = _RAW_DTYPE_MAP[dtype]
    lx, ly, lz = (int(s) for s in shape)
    arr = array.array(tc)
    arr.frombytes(data)
    if endian not in ("little", "big"):
        raise ValueError(f"Invalid endian={endian!r} (expected 'little' or 'big')")
    if endian != sys.byteorder and tc in ("H", "f"):
        arr.byteswap()
    if len(arr) != lx * ly * lz:
        raise ValueError(f"Raw binary length {len(arr)} != {lx}*{ly}*{lz}={lx*ly*lz}")
    return arr, (lx, ly, lz)


def _normalize_grayscale_volume(volume: object) -> Tuple[array.array, Optional[Tuple[int, int, int]]]:
    """Convert `array.array`, `bytes`, `numpy.ndarray`, or flat sequence into a C-order `array.array`."""
    if isinstance(volume, array.array) and volume.typecode in ("B", "H", "f", "d"):
        return volume, None
    if isinstance(volume, (bytes, bytearray)):
        arr = array.array("B")
        arr.frombytes(volume)
        return arr, None
    # Duck-type NumPy ndarray without importing NumPy!
    if hasattr(volume, "dtype") and hasattr(volume, "shape") and hasattr(volume, "tobytes"):
        vshape = tuple(int(s) for s in volume.shape)  # type: ignore[union-attr]
        dstr = str(volume.dtype)  # type: ignore[union-attr]
        tc_map = {"uint8": "B", "uint16": "H", "float32": "f", "float64": "d"}
        if dstr not in tc_map:
            import numpy as np

            arr_np = np.ascontiguousarray(volume, dtype=np.float32)
            tc = "f"
        else:
            import numpy as np

            arr_np = np.ascontiguousarray(volume)
            tc = tc_map[dstr]
        arr = array.array(tc)
        arr.frombytes(arr_np.tobytes())
        return arr, vshape if len(vshape) == 3 else None
    # Generic Python sequence (flat or nested 3D lists)
    if isinstance(volume, (list, tuple)) and volume and isinstance(volume[0], (list, tuple)):
        lx = len(volume)
        ly = len(volume[0])
        lz = len(volume[0][0])
        flat = array.array("f", (float(v) for pl in volume for row in pl for v in row))
        return flat, (lx, ly, lz)
    return array.array("f", (float(v) for v in volume)), None  # type: ignore[union-attr]


def _validate_float_array_finite(arr: array.array) -> None:
    """Reject NaN/Inf voxels in floating-point 3D volumes (zero cost on integer uint8/uint16)."""
    if arr.typecode not in ("f", "d"):
        return
    if not all(math.isfinite(v) for v in arr):
        bad_idx = next(i for i, v in enumerate(arr) if not math.isfinite(v))
        raise ValueError(f"Non-finite floating-point voxel {arr[bad_idx]!r} at flat index {bad_idx}")


def pack_grayscale_64thresholds(
    volume: object,
    thresholds: Sequence[float],
    pore_below: bool = True,
    c99_backend: Optional[C99BitSliceBackend] = None,
) -> array.array:
    """Pack up to 64 segmentation thresholds of a single 3D grayscale volume into ONE `uint64[N]`
    bit-sliced occupancy array (`bit r = 1` iff `vol[i] <= thresholds[r]` when `pore_below=True`,
    else `vol[i] >= thresholds[r]`).

    Uses O(1) LUT + OpenMP C99 acceleration on Linux/WSL 2 (< 2 ms for 128^3!) and a bit-exact
    pure-stdlib LUT fallback on Windows."""
    n_thr = len(thresholds)
    if not (1 <= n_thr <= 64):
        raise ValueError(f"thresholds length must be in 1..64, got {n_thr}")
    arr, _ = _normalize_grayscale_volume(volume)
    _validate_float_array_finite(arr)
    thr_f = [float(t) for t in thresholds]
    if not all(math.isfinite(t) for t in thr_f):
        raise ValueError("All segmentation thresholds must be finite numbers")

    if c99_backend is not None and arr.typecode in ("B", "H", "f"):
        return c99_backend.pack_64thresholds(arr, thr_f, pore_below=pore_below)

    # Pure-stdlib fast LUT path for uint8 / uint16, direct comparison for float32/float64
    n = len(arr)
    if arr.typecode == "B":
        lut = [0] * 256
        for v in range(256):
            m = 0
            for r, t in enumerate(thr_f):
                if (v <= t) if pore_below else (v >= t):
                    m |= 1 << r
            lut[v] = m
        return array.array("Q", (lut[v] for v in arr))
    if arr.typecode == "H":
        lut16 = [0] * 65536
        for v in range(65536):
            m = 0
            for r, t in enumerate(thr_f):
                if (v <= t) if pore_below else (v >= t):
                    m |= 1 << r
            lut16[v] = m
        return array.array("Q", (lut16[v] for v in arr))

    out = array.array("Q", [0]) * n
    if pore_below:
        for i, v in enumerate(arr):
            m = 0
            for r, t in enumerate(thr_f):
                if v <= t:
                    m |= 1 << r
            out[i] = m
    else:
        for i, v in enumerate(arr):
            m = 0
            for r, t in enumerate(thr_f):
                if v >= t:
                    m |= 1 << r
            out[i] = m
    return out


def _porous_metrics_pure_python(occ: array.array, L: int, max_iters: int = 4096) -> dict:
    """Bit-exact pure-Python 64-replica porous-media fallback (for Windows small-volume tests)."""
    if L < 1:
        raise ValueError(f"L must be >= 1, got {L}")
    if L < 2:
        tot_list = [1 if (occ[0] & (1 << r)) else 0 for r in range(64)]
        zeros64 = [0] * 64
        return {
            "span_mask": 0,
            "min_steps": [-1] * 64,
            "tortuosity": [float("inf")] * 64,
            "tot_open": tot_list,
            "eff_open": list(zeros64),
            "dead_open": list(zeros64),
            "iso_open": list(tot_list),
            "phi_tot": [float(v) for v in tot_list],
            "phi_eff": [0.0] * 64,
            "phi_dead": [0.0] * 64,
            "phi_iso": [float(v) for v in tot_list],
        }
    L2 = L * L
    N = L * L2
    cur = array.array("Q", [0]) * N
    for x in range(L):
        for y in range(L):
            idx = x * L2 + y * L
            cur[idx] = occ[idx]
    min_steps = [-1] * 64
    seen_bottom = 0
    for it in range(1, max_iters + 1):
        nxt = array.array("Q", [0]) * N
        changed = 0
        bottom_now = 0
        for x in range(L):
            xm = (L - 1) if x == 0 else (x - 1)
            xp = 0 if x == L - 1 else (x + 1)
            rx, rxm, rxp = x * L2, xm * L2, xp * L2
            for y in range(L):
                ym = (L - 1) if y == 0 else (y - 1)
                yp = 0 if y == L - 1 else (y + 1)
                b = rx + y * L
                bym, byp = rx + ym * L, rx + yp * L
                bxm, bxp = rxm + y * L, rxp + y * L
                for z in range(L):
                    idx = b + z
                    w = cur[idx]
                    grow = w | cur[bxm + z] | cur[bxp + z] | cur[bym + z] | cur[byp + z]
                    if z > 0:
                        grow |= cur[idx - 1]
                    if z + 1 < L:
                        grow |= cur[idx + 1]
                    nw = occ[idx] & grow
                    nxt[idx] = nw
                    changed |= nw ^ w
                    if z == L - 1:
                        bottom_now |= nw
        newly = bottom_now & (~seen_bottom)
        while newly:
            lsb = newly & -newly
            r = lsb.bit_length() - 1
            min_steps[r] = it
            newly ^= lsb
        seen_bottom |= bottom_now
        cur = nxt
        if not changed:
            break
    wet_down = cur

    cur_up = array.array("Q", [0]) * N
    for x in range(L):
        for y in range(L):
            idx = x * L2 + y * L + (L - 1)
            cur_up[idx] = occ[idx]
    for _ in range(1, max_iters + 1):
        nxt = array.array("Q", [0]) * N
        changed = 0
        for x in range(L):
            xm = (L - 1) if x == 0 else (x - 1)
            xp = 0 if x == L - 1 else (x + 1)
            rx, rxm, rxp = x * L2, xm * L2, xp * L2
            for y in range(L):
                ym = (L - 1) if y == 0 else (y - 1)
                yp = 0 if y == L - 1 else (y + 1)
                b = rx + y * L
                bym, byp = rx + ym * L, rx + yp * L
                bxm, bxp = rxm + y * L, rxp + y * L
                for z in range(L):
                    idx = b + z
                    w = cur_up[idx]
                    grow = w | cur_up[bxm + z] | cur_up[bxp + z] | cur_up[bym + z] | cur_up[byp + z]
                    if z > 0:
                        grow |= cur_up[idx - 1]
                    if z + 1 < L:
                        grow |= cur_up[idx + 1]
                    nw = occ[idx] & grow
                    nxt[idx] = nw
                    changed |= nw ^ w
        cur_up = nxt
        if not changed:
            break

    tot_list = [0] * 64
    eff_list = [0] * 64
    dead_list = [0] * 64
    for i in range(N):
        wt, wd, wu = occ[i], wet_down[i], cur_up[i]
        we = wd & wu
        wx = wd ^ wu
        while wt:
            lsb = wt & -wt; tot_list[lsb.bit_length() - 1] += 1; wt ^= lsb
        while we:
            lsb = we & -we; eff_list[lsb.bit_length() - 1] += 1; we ^= lsb
        while wx:
            lsb = wx & -wx; dead_list[lsb.bit_length() - 1] += 1; wx ^= lsb
    iso_list = [tot_list[r] - eff_list[r] - dead_list[r] for r in range(64)]
    tort_list = [s / float(L - 1) if s > 0 else float("inf") for s in min_steps]
    return {
        "span_mask": seen_bottom,
        "min_steps": min_steps,
        "tortuosity": tort_list,
        "tot_open": tot_list,
        "eff_open": eff_list,
        "dead_open": dead_list,
        "iso_open": iso_list,
        "phi_tot": [v / N for v in tot_list],
        "phi_eff": [v / N for v in eff_list],
        "phi_dead": [v / N for v in dead_list],
        "phi_iso": [v / N for v in iso_list],
    }


def select_microct_backend(
    L: int,
    backend: str = "auto",
    has_c99: bool = False,
    has_gpu: bool = False,
) -> str:
    """Resolve micro-CT backend (`'gpu'`, `'c99'`, or `'py'`) using the empirical `TF-11` rule.

    - `'auto'`: prefers `'gpu'` when `L >= AUTO_GPU_MIN_L` (96) and GPU+C99 are available;
      prefers `'c99'` for `L < 96` (faster on 64^3 porous percolation than GPU dispatch overhead!);
      falls back to `'py'` when C99 is unavailable (e.g. Windows).
    - `'cpu'`: portable alias for `'c99'` when C99 is available, else `'py'`.
    - `'gpu'`, `'c99'`, `'py'`: explicit manual overrides.
    """
    req = backend.lower().strip()
    if req == "auto":
        if L >= AUTO_GPU_MIN_L and has_gpu and has_c99:
            return "gpu"
        if has_c99:
            return "c99"
        return "py"
    if req == "cpu":
        return "c99" if has_c99 else "py"
    if req in ("gpu", "c99", "py"):
        return req
    raise ValueError(f"Unknown backend {backend!r} (expected 'auto', 'cpu', 'c99', 'gpu', or 'py')")


def _sws579_11_pure_python(
    occ: array.array,
    L: int,
    active_mask: int = 0xFFFFFFFFFFFFFFFF,
    max_ticks: int = 20480,
) -> dict:
    """Pure-Python stdlib bit-exact mirror of `percolation3d_bitsliced64_sws579_11` (0 NumPy).
    Strictly convex wall-safe 2-ring bit-sliced Chamfer: face=5, edge=7, corner=9, knight=11, scale=5.0."""
    t0 = time.perf_counter()
    active = active_mask & 0xFFFFFFFFFFFFFFFF
    min_ticks = [-1] * 64
    if L < 2 or active == 0:
        return {
            "span_mask": 0,
            "min_ticks": min_ticks,
            "tortuosity": [float("inf")] * 64,
            "ticks_run": 0,
            "compute_ms": 0.0,
            "ram_mb": round(12 * (L ** 3) * 8 / (1024.0 * 1024.0), 2),
        }
    L2 = L * L
    N = L * L2
    RING = 12
    ring = [[0] * N for _ in range(RING)]
    p0 = ring[0]
    for x in range(L):
        rx = x * L2
        for y in range(L):
            idx = rx + y * L
            p0[idx] = occ[idx] & active

    seen_bottom = 0
    quiet_streak = 0
    ticks_run = 0

    for t in range(1, max_ticks + 1):
        ticks_run = t
        cur = ring[(t - 1) % RING]
        nxt = ring[t % RING]
        pf = ring[(t - 5) % RING] if t >= 5 else None
        pe = ring[(t - 7) % RING] if t >= 7 else None
        pc = ring[(t - 9) % RING] if t >= 9 else None
        pk = ring[(t - 11) % RING] if t >= 11 else None
        any_changed = 0
        bottom_now = 0

        for x in range(L):
            xm = (L - 1) if x == 0 else (x - 1)
            xp = 0 if x == L - 1 else (x + 1)
            xm2 = (x - 2 + L) if x < 2 else (x - 2)
            xp2 = (x + 2 - L) if x + 2 >= L else (x + 2)
            rx, rxm, rxp, rxm2, rxp2 = x * L2, xm * L2, xp * L2, xm2 * L2, xp2 * L2
            for y in range(L):
                ym = (L - 1) if y == 0 else (y - 1)
                yp = 0 if y == L - 1 else (y + 1)
                ym2 = (y - 2 + L) if y < 2 else (y - 2)
                yp2 = (y + 2 - L) if y + 2 >= L else (y + 2)

                b = rx + y * L
                bxm, bxp = rxm + y * L, rxp + y * L
                bym, byp = rx + ym * L, rx + yp * L
                bxmm, bxmp = rxm + ym * L, rxm + yp * L
                bxpm, bxpp = rxp + ym * L, rxp + yp * L
                bxm2, bxp2 = rxm2 + y * L, rxp2 + y * L
                bym2, byp2 = rx + ym2 * L, rx + yp2 * L
                bxm2m, bxm2p = rxm2 + ym * L, rxm2 + yp * L
                bxp2m, bxp2p = rxp2 + ym * L, rxp2 + yp * L
                bxmm2, bxmp2 = rxm + ym2 * L, rxm + yp2 * L
                bxpm2, bxpp2 = rxp + ym2 * L, rxp + yp2 * L

                for z in range(L):
                    idx = b + z
                    o = occ[idx] & active
                    w = cur[idx]
                    if o == 0 or w == o:
                        nxt[idx] = w
                        if z == L - 1:
                            bottom_now |= w
                        continue
                    grow = w
                    if pf is not None:
                        grow |= pf[bxm + z] | pf[bxp + z] | pf[bym + z] | pf[byp + z]
                        if z > 0:
                            grow |= pf[idx - 1]
                        if z + 1 < L:
                            grow |= pf[idx + 1]
                    if pe is not None:
                        oxm = occ[bxm + z]
                        oxp = occ[bxp + z]
                        oym = occ[bym + z]
                        oyp = occ[byp + z]
                        ozm = occ[idx - 1] if z > 0 else 0
                        ozp = occ[idx + 1] if z + 1 < L else 0
                        grow |= pe[bxmm + z] & oxm & oym
                        grow |= pe[bxmp + z] & oxm & oyp
                        grow |= pe[bxpm + z] & oxp & oym
                        grow |= pe[bxpp + z] & oxp & oyp
                        if z > 0:
                            zm = z - 1
                            grow |= pe[bxm + zm] & oxm & ozm
                            grow |= pe[bxp + zm] & oxp & ozm
                            grow |= pe[bym + zm] & oym & ozm
                            grow |= pe[byp + zm] & oyp & ozm
                        if z + 1 < L:
                            zp = z + 1
                            grow |= pe[bxm + zp] & oxm & ozp
                            grow |= pe[bxp + zp] & oxp & ozp
                            grow |= pe[bym + zp] & oym & ozp
                            grow |= pe[byp + zp] & oyp & ozp
                        if pc is not None:
                            oxymm = occ[bxmm + z]
                            oxymp = occ[bxmp + z]
                            oxypm = occ[bxpm + z]
                            oxypp = occ[bxpp + z]
                            oxzmm = occ[bxm + z - 1] if z > 0 else 0
                            oxzpm = occ[bxp + z - 1] if z > 0 else 0
                            oyzmm = occ[bym + z - 1] if z > 0 else 0
                            oyzpm = occ[byp + z - 1] if z > 0 else 0
                            oxzmp = occ[bxm + z + 1] if z + 1 < L else 0
                            oxzpp = occ[bxp + z + 1] if z + 1 < L else 0
                            oyzmp = occ[bym + z + 1] if z + 1 < L else 0
                            oyzpp = occ[byp + z + 1] if z + 1 < L else 0
                            if z > 0:
                                zm = z - 1
                                grow |= pc[bxmm + zm] & oxm & oym & ozm & oxymm & oxzmm & oyzmm
                                grow |= pc[bxmp + zm] & oxm & oyp & ozm & oxymp & oxzmm & oyzpm
                                grow |= pc[bxpm + zm] & oxp & oym & ozm & oxypm & oxzpm & oyzmm
                                grow |= pc[bxpp + zm] & oxp & oyp & ozm & oxypp & oxzpm & oyzpm
                            if z + 1 < L:
                                zp = z + 1
                                grow |= pc[bxmm + zp] & oxm & oym & ozp & oxymm & oxzmp & oyzmp
                                grow |= pc[bxmp + zp] & oxm & oyp & ozp & oxymp & oxzmp & oyzpp
                                grow |= pc[bxpm + zp] & oxp & oym & ozp & oxypm & oxzpp & oyzmp
                                grow |= pc[bxpp + zp] & oxp & oyp & ozp & oxypp & oxzpp & oyzpp
                            if pk is not None:
                                grow |= pk[bxm2m + z] & oxm & oxymm
                                grow |= pk[bxmm2 + z] & oym & oxymm
                                grow |= pk[bxm2p + z] & oxm & oxymp
                                grow |= pk[bxmp2 + z] & oyp & oxymp
                                grow |= pk[bxp2m + z] & oxp & oxypm
                                grow |= pk[bxpm2 + z] & oym & oxypm
                                grow |= pk[bxp2p + z] & oxp & oxypp
                                grow |= pk[bxpp2 + z] & oyp & oxypp
                                if z > 0:
                                    zm = z - 1
                                    grow |= pk[bxm2 + zm] & oxm & oxzmm
                                    grow |= pk[bxp2 + zm] & oxp & oxzpm
                                    grow |= pk[bym2 + zm] & oym & oyzmm
                                    grow |= pk[byp2 + zm] & oyp & oyzpm
                                if z >= 2:
                                    zm2 = z - 2
                                    grow |= pk[bxm + zm2] & ozm & oxzmm
                                    grow |= pk[bxp + zm2] & ozm & oxzpm
                                    grow |= pk[bym + zm2] & ozm & oyzmm
                                    grow |= pk[byp + zm2] & ozm & oyzpm
                                if z + 1 < L:
                                    zp = z + 1
                                    grow |= pk[bxm2 + zp] & oxm & oxzmp
                                    grow |= pk[bxp2 + zp] & oxp & oxzpp
                                    grow |= pk[bym2 + zp] & oym & oyzmp
                                    grow |= pk[byp2 + zp] & oyp & oyzpp
                                if z + 2 < L:
                                    zp2 = z + 2
                                    grow |= pk[bxm + zp2] & ozp & oxzmp
                                    grow |= pk[bxp + zp2] & ozp & oxzpp
                                    grow |= pk[bym + zp2] & ozp & oyzmp
                                    grow |= pk[byp + zp2] & ozp & oyzpp
                    nw = o & grow
                    nxt[idx] = nw
                    any_changed |= nw ^ w
                    if z == L - 1:
                        bottom_now |= nw

        newly = bottom_now & (~seen_bottom)
        while newly:
            lsb = newly & -newly
            min_ticks[lsb.bit_length() - 1] = t
            newly ^= lsb
        seen_bottom |= bottom_now

        if (active & (~seen_bottom)) == 0:
            break
        if any_changed == 0:
            quiet_streak += 1
            if quiet_streak >= 11:
                break
        else:
            quiet_streak = 0

    denom = 5.0 * float(L - 1)
    tau_list = [(mt / denom) if mt > 0 else float("inf") for mt in min_ticks]
    return {
        "span_mask": seen_bottom,
        "min_ticks": min_ticks,
        "tortuosity": tau_list,
        "ticks_run": ticks_run,
        "compute_ms": (time.perf_counter() - t0) * 1000.0,
        "ram_mb": round(12 * (L ** 3) * 8 / (1024.0 * 1024.0), 2),
    }


def _normalize_metric(metric: str) -> str:
    m = metric.lower().strip()
    if m not in ("l1", "sws_579_11"):
        raise ValueError(f"Unknown metric {metric!r} (expected 'l1' or 'sws_579_11')")
    return m


def _compute_sws579_11_overlay(
    occ: array.array,
    L: int,
    raw_l1: dict,
    n_thr: int,
    cpu: Optional[C99BitSliceBackend],
    n_threads: int,
    gpu: Optional[OpenCLBitSliceBackend] = None,
    check_every: int = 32,
) -> dict:
    """Compute strictly convex wall-safe Euclidean Chamfer (`sws_579_11`) over the exact spanning
    threshold bits identified by L1 (guaranteed identical `span_mask` & `T_c`, zero tunneling!).
    Uses OpenCL GPU when `gpu` is provided (`backend="gpu"` or `backend="auto"` with `L >= AUTO_GPU_MIN_L`)."""
    span_mask = int(raw_l1["span_mask"])
    pos_steps = [int(s) for s in raw_l1["min_steps"][:n_thr] if int(s) > 0]
    max_ticks = (5 * max(pos_steps) + 12) if pos_steps else 16
    if gpu is not None:
        return gpu.percolation_sws579_11(occ, L, active_mask=span_mask, max_ticks=max_ticks, check_every=check_every)
    if cpu is not None:
        res_c = cpu.percolation_sws579_11(occ, L, active_mask=span_mask, max_ticks=max_ticks, n_threads=n_threads)
        res_c["sws_backend"] = "c99"
        return res_c
    res_p = _sws579_11_pure_python(occ, L, active_mask=span_mask, max_ticks=max_ticks)
    res_p["sws_backend"] = "py"
    return res_p


def analyze_microct_64thresholds(
    volume: object,
    L: Optional[int] = None,
    thresholds: Optional[Sequence[float]] = None,
    pore_below: bool = True,
    backend: str = "auto",
    metric: str = "l1",
    max_iters: int = 4096,
    n_threads: int = 8,
    check_every: int = 16,
    cpu_backend: Optional[C99BitSliceBackend] = None,
    gpu_backend: Optional[OpenCLBitSliceBackend] = None,
) -> dict:
    """Single-pass 64-threshold 3D micro-CT porosity & geodesic tortuosity analyzer (0 CUDA).

    Packs 64 segmentation thresholds of ONE 3D grayscale volume into a single `uint64[L^3]` grid
    and computes the complete threshold-sensitivity curve in one C99/OpenMP or Intel Arc OpenCL pass:
      `phi_tot(T)`, `phi_eff(T)`, `phi_dead(T)`, `phi_iso(T)`, `tau_geo(T)`, `spanned(T)`, and
      percolation threshold `T_c` (bracketed between consecutive thresholds).

    Geodesic distance metric (`metric`):
      - `"l1"` (default, 100% backward compatible, 16 MB on 128^3): 6-connected Manhattan BFS.
      - `"sws_579_11"` (`PF-03a`, ~192 MB on 128^3): strictly convex wall-safe 2-ring bit-sliced
        Euclidean Chamfer (face=5, edge=7, corner=9, knight=11; < 5% error vs 3D FMM2; 0 diagonal
        tunneling; 100% preserves `span_mask` and `T_c`!).

    Backend selection (`backend="auto"`, `TF-11` empirical threshold):
      - `L <= 64` (i.e. `< AUTO_GPU_MIN_L = 96`): prefers C99/OpenMP CPU (avoids OpenCL dispatch overhead).
      - `L >= 96`: prefers OpenCL 2D-SLM GPU when available.
      - Explicit overrides `"cpu"`, `"c99"`, `"gpu"`, `"py"` always take precedence.
    """
    metric_norm = _normalize_metric(metric)
    arr, inferred_shape = _normalize_grayscale_volume(volume)
    _validate_float_array_finite(arr)
    if L is None:
        if inferred_shape is not None:
            if inferred_shape[0] != inferred_shape[1] or inferred_shape[1] != inferred_shape[2]:
                raise ValueError(f"Expected cubic volume (L,L,L), got shape {inferred_shape}")
            L = inferred_shape[0]
        else:
            L = int(round(len(arr) ** (1.0 / 3.0)))
    if L < 2 or L * L * L != len(arr):
        raise ValueError(f"Expected cubic volume of length L^3 with L>=2, got L={L}, len={len(arr)}")

    if thresholds is None:
        vmin = float(min(arr))
        vmax = float(max(arr))
        if vmax <= vmin:
            thr_list = [vmin] * 64
        else:
            thr_list = [vmin + (vmax - vmin) * k / 63.0 for k in range(64)]
    else:
        thr_list = [float(t) for t in thresholds]
    n_thr = len(thr_list)
    if not (1 <= n_thr <= 64):
        raise ValueError(f"Expected 1..64 thresholds, got {n_thr}")

    # Probe available backends & resolve via TF-11 rule
    req = backend.lower().strip()
    cpu = cpu_backend
    gpu = gpu_backend
    if req in ("auto", "cpu"):
        if sys.platform != "win32":
            if cpu is None:
                try:
                    cpu = C99BitSliceBackend()
                except Exception:
                    cpu = None
            if req == "auto" and L >= AUTO_GPU_MIN_L and cpu is not None and gpu is None:
                try:
                    gpu = OpenCLBitSliceBackend()
                except Exception:
                    gpu = None
        chosen = select_microct_backend(L, backend=req, has_c99=(cpu is not None), has_gpu=(gpu is not None))
    elif req == "gpu":
        if cpu is None:
            cpu = C99BitSliceBackend()
        if gpu is None:
            gpu = OpenCLBitSliceBackend()
        chosen = "gpu"
    elif req == "c99":
        if cpu is None:
            cpu = C99BitSliceBackend()
        chosen = "c99"
    elif req == "py":
        chosen = "py"
    else:
        raise ValueError(f"Unknown backend {backend!r} (expected 'auto', 'cpu', 'c99', 'gpu', or 'py')")

    t0 = time.perf_counter()
    occ = pack_grayscale_64thresholds(arr, thr_list, pore_below=pore_below, c99_backend=cpu)
    t_pack = time.perf_counter() - t0

    t1 = time.perf_counter()
    if chosen == "gpu":
        assert gpu is not None and cpu is not None
        raw = gpu.percolation_porous_metrics(occ, L, cpu_counter=cpu, max_iters=max_iters, check_every=check_every)
        dev_name = gpu.device_name
    elif chosen == "c99":
        assert cpu is not None
        raw = cpu.percolation_porous_metrics(occ, L, max_iters=max_iters, n_threads=n_threads)
        dev_name = "C99/OpenMP CPU"
    else:
        raw = _porous_metrics_pure_python(occ, L, max_iters=max_iters)
        dev_name = "Pure Python stdlib"
    t_comp = time.perf_counter() - t1

    sws_info: Optional[dict] = None
    if metric_norm == "sws_579_11":
        sws_info = _compute_sws579_11_overlay(
            occ,
            L,
            raw,
            n_thr,
            cpu=(cpu if chosen != "py" else None),
            n_threads=n_threads,
            gpu=(gpu if chosen == "gpu" else None),
            check_every=max(32, check_every),
        )
        if int(sws_info["span_mask"]) != int(raw["span_mask"]):
            raise RuntimeError(
                f"Internal wall-safe invariant violated: sws span_mask {sws_info['span_mask']:#x} != L1 {raw['span_mask']:#x}"
            )
        t_comp += sws_info["compute_ms"] / 1000.0

    spanned = [bool((raw["span_mask"] >> r) & 1) for r in range(n_thr)]
    # Identify critical percolation threshold T_c along sorted threshold order
    order = sorted(range(n_thr), key=lambda r: thr_list[r], reverse=(not pore_below))
    tc_val: Optional[float] = None
    tc_bracket: Optional[Tuple[float, float]] = None
    for pos, r in enumerate(order):
        if spanned[r]:
            tc_val = thr_list[r]
            prev_t = thr_list[order[pos - 1]] if pos > 0 else thr_list[r]
            tc_bracket = (min(prev_t, thr_list[r]), max(prev_t, thr_list[r]))
            break

    tau_l1 = raw["tortuosity"][:n_thr]
    tau_out = sws_info["tortuosity"][:n_thr] if sws_info is not None else tau_l1
    res_out = {
        "backend": chosen,
        "metric": metric_norm,
        "device_name": dev_name,
        "L": L,
        "n_thresholds": n_thr,
        "pore_below": pore_below,
        "thresholds": thr_list,
        "span_mask": raw["span_mask"],
        "spanned": spanned,
        "min_steps": raw["min_steps"][:n_thr],
        "tortuosity": tau_out,
        "tortuosity_l1": tau_l1,
        "tot_open": raw["tot_open"][:n_thr],
        "eff_open": raw["eff_open"][:n_thr],
        "dead_open": raw["dead_open"][:n_thr],
        "iso_open": raw["iso_open"][:n_thr],
        "phi_tot": raw["phi_tot"][:n_thr],
        "phi_eff": raw["phi_eff"][:n_thr],
        "phi_dead": raw["phi_dead"][:n_thr],
        "phi_iso": raw["phi_iso"][:n_thr],
        "percolation_threshold_Tc": tc_val,
        "percolation_bracket": tc_bracket,
        "pack_ms": t_pack * 1000.0,
        "compute_ms": t_comp * 1000.0,
        "gpu_kernel_ms": raw.get("gpu_time_s", t_comp) * 1000.0 if chosen == "gpu" else None,
        "total_ms": (t_pack + t_comp) * 1000.0,
    }
    if sws_info is not None:
        res_out["sws_min_ticks"] = sws_info["min_ticks"][:n_thr]
        res_out["sws_ticks_run"] = sws_info["ticks_run"]
        res_out["sws_compute_ms"] = sws_info["compute_ms"]
        res_out["sws_ram_mb"] = sws_info["ram_mb"]
        res_out["sws_backend"] = sws_info.get("sws_backend", chosen)
    return res_out


def _transpose_u64_axis_to_z_py(occ: array.array, L: int, axis: int) -> array.array:
    """Pure-Python 3D axis transpose moving `axis` (`0=X`, `1=Y`, `2=Z`) to inner Z axis."""
    if axis == 2:
        return occ
    L2 = L * L
    out = array.array("Q", [0]) * (L * L2)
    if axis == 1:
        for x in range(L):
            rx = x * L2
            for y in range(L):
                src_xy = rx + y * L
                for z in range(L):
                    out[rx + z * L + y] = occ[src_xy + z]
        return out
    if axis == 0:
        for y in range(L):
            dst_y = y * L2
            for z in range(L):
                dst_yz = dst_y + z * L
                for x in range(L):
                    out[dst_yz + x] = occ[x * L2 + y * L + z]
        return out
    raise ValueError(f"axis must be 0, 1, or 2, got {axis}")


def _extract_tc_info(
    thr_list: Sequence[float], spanned: Sequence[bool], pore_below: bool
) -> Tuple[Optional[int], Optional[float], Optional[Tuple[float, float]]]:
    order = sorted(range(len(thr_list)), key=lambda r: thr_list[r], reverse=(not pore_below))
    for pos, r in enumerate(order):
        if spanned[r]:
            prev_t = thr_list[order[pos - 1]] if pos > 0 else thr_list[r]
            return r, thr_list[r], (min(prev_t, thr_list[r]), max(prev_t, thr_list[r]))
    return None, None, None


def analyze_microct_anisotropy_3axis(
    volume: object,
    L: Optional[int] = None,
    thresholds: Optional[Sequence[float]] = None,
    pore_below: bool = True,
    backend: str = "auto",
    metric: str = "l1",
    max_iters: int = 4096,
    n_threads: int = 8,
    check_every: int = 16,
    cpu_backend: Optional[C99BitSliceBackend] = None,
    gpu_backend: Optional[OpenCLBitSliceBackend] = None,
) -> dict:
    """Single-call, zero-CUDA 3-axis 64-threshold 3D anisotropy tensor analyzer
    (`192` full 3D volumes = `64` thresholds x `3` orthogonal axes `X, Y, Z`, `0` bit diffs!).

    Supports both fast 6-connected `metric="l1"` (default, 16 MB on 128^3) and strictly convex
    wall-safe Euclidean 2-ring bit-sliced Chamfer `metric="sws_579_11"` (`PF-03a`, < 5% vs FMM2,
    0 diagonal tunneling, 100% identical `T_c` along all 3 axes!).
    """
    metric_norm = _normalize_metric(metric)
    arr, inferred_shape = _normalize_grayscale_volume(volume)
    _validate_float_array_finite(arr)
    if L is None:
        if inferred_shape is not None:
            if inferred_shape[0] != inferred_shape[1] or inferred_shape[1] != inferred_shape[2]:
                raise ValueError(f"Expected cubic volume (L,L,L), got shape {inferred_shape}")
            L = inferred_shape[0]
        else:
            L = int(round(len(arr) ** (1.0 / 3.0)))
    if L < 2 or L * L * L != len(arr):
        raise ValueError(f"Expected cubic volume of length L^3 with L>=2, got L={L}, len={len(arr)}")

    if thresholds is None:
        vmin = float(min(arr))
        vmax = float(max(arr))
        thr_list = [vmin] * 64 if vmax <= vmin else [vmin + (vmax - vmin) * k / 63.0 for k in range(64)]
    else:
        thr_list = [float(t) for t in thresholds]
    n_thr = len(thr_list)
    if not (1 <= n_thr <= 64):
        raise ValueError(f"Expected 1..64 thresholds, got {n_thr}")

    req = backend.lower().strip()
    cpu = cpu_backend
    gpu = gpu_backend
    if req in ("auto", "cpu"):
        if sys.platform != "win32":
            if cpu is None:
                try:
                    cpu = C99BitSliceBackend()
                except Exception:
                    cpu = None
            if req == "auto" and L >= AUTO_GPU_MIN_L and cpu is not None and gpu is None:
                try:
                    gpu = OpenCLBitSliceBackend()
                except Exception:
                    gpu = None
        chosen = select_microct_backend(L, backend=req, has_c99=(cpu is not None), has_gpu=(gpu is not None))
    elif req == "gpu":
        if cpu is None:
            cpu = C99BitSliceBackend()
        if gpu is None:
            gpu = OpenCLBitSliceBackend()
        chosen = "gpu"
    elif req == "c99":
        if cpu is None:
            cpu = C99BitSliceBackend()
        chosen = "c99"
    elif req == "py":
        chosen = "py"
    else:
        raise ValueError(f"Unknown backend {backend!r} (expected 'auto', 'cpu', 'c99', 'gpu', or 'py')")

    t_start = time.perf_counter()
    occ_z = pack_grayscale_64thresholds(arr, thr_list, pore_below=pore_below, c99_backend=cpu)
    t_pack = time.perf_counter() - t_start

    axis_names = ("x", "y", "z")
    axes_out: Dict[str, dict] = {}
    t_trans_acc = 0.0
    t_comp_acc = 0.0
    dev_name = "Pure Python stdlib"

    for ax_idx, ax_name in enumerate(axis_names):
        tt0 = time.perf_counter()
        if ax_idx == 2:
            occ_ax = occ_z
        elif cpu is not None:
            occ_ax = cpu.transpose_axis_to_z(occ_z, L, ax_idx)
        else:
            occ_ax = _transpose_u64_axis_to_z_py(occ_z, L, ax_idx)
        t_trans_acc += time.perf_counter() - tt0

        tc0 = time.perf_counter()
        if chosen == "gpu":
            assert gpu is not None and cpu is not None
            raw = gpu.percolation_porous_metrics(occ_ax, L, cpu_counter=cpu, max_iters=max_iters, check_every=check_every)
            dev_name = gpu.device_name
        elif chosen == "c99":
            assert cpu is not None
            raw = cpu.percolation_porous_metrics(occ_ax, L, max_iters=max_iters, n_threads=n_threads)
            dev_name = "C99/OpenMP CPU"
        else:
            raw = _porous_metrics_pure_python(occ_ax, L, max_iters=max_iters)
            dev_name = "Pure Python stdlib"
        dt_ax = time.perf_counter() - tc0
        sws_ax: Optional[dict] = None
        if metric_norm == "sws_579_11":
            sws_ax = _compute_sws579_11_overlay(
                occ_ax,
                L,
                raw,
                n_thr,
                cpu=(cpu if chosen != "py" else None),
                n_threads=n_threads,
                gpu=(gpu if chosen == "gpu" else None),
                check_every=max(32, check_every),
            )
            if int(sws_ax["span_mask"]) != int(raw["span_mask"]):
                raise RuntimeError(
                    f"Internal wall-safe invariant violated on axis {ax_name}: {sws_ax['span_mask']:#x} != {raw['span_mask']:#x}"
                )
            dt_ax += sws_ax["compute_ms"] / 1000.0
        t_comp_acc += dt_ax

        spanned = [bool((raw["span_mask"] >> r) & 1) for r in range(n_thr)]
        tc_idx, tc_val, tc_brk = _extract_tc_info(thr_list, spanned, pore_below)
        tau_l1_ax = raw["tortuosity"][:n_thr]
        tau_ax = sws_ax["tortuosity"][:n_thr] if sws_ax is not None else tau_l1_ax
        ax_entry = {
            "axis": ax_name,
            "span_mask": raw["span_mask"],
            "spanned": spanned,
            "min_steps": raw["min_steps"][:n_thr],
            "tortuosity": tau_ax,
            "tortuosity_l1": tau_l1_ax,
            "tot_open": raw["tot_open"][:n_thr],
            "eff_open": raw["eff_open"][:n_thr],
            "dead_open": raw["dead_open"][:n_thr],
            "iso_open": raw["iso_open"][:n_thr],
            "phi_tot": raw["phi_tot"][:n_thr],
            "phi_eff": raw["phi_eff"][:n_thr],
            "phi_dead": raw["phi_dead"][:n_thr],
            "phi_iso": raw["phi_iso"][:n_thr],
            "percolation_threshold_Tc": tc_val,
            "percolation_threshold_index": tc_idx,
            "percolation_bracket": tc_brk,
            "compute_ms": dt_ax * 1000.0,
        }
        if sws_ax is not None:
            ax_entry["sws_min_ticks"] = sws_ax["min_ticks"][:n_thr]
            ax_entry["sws_ticks_run"] = sws_ax["ticks_run"]
            ax_entry["sws_compute_ms"] = sws_ax["compute_ms"]
            ax_entry["sws_ram_mb"] = sws_ax["ram_mb"]
            ax_entry["sws_backend"] = sws_ax.get("sws_backend", chosen)
        axes_out[ax_name] = ax_entry

    total_ms = (time.perf_counter() - t_start) * 1000.0
    anisotropy_tau: List[Optional[float]] = []
    anisotropy_phi_eff: List[Optional[float]] = []
    finite_anis: List[Tuple[float, float]] = []  # (A_tau, T)
    fast_wins: Dict[str, int] = {"x": 0, "y": 0, "z": 0}
    n_unidirectional = 0

    for r in range(n_thr):
        taus = {a: axes_out[a]["tortuosity"][r] for a in axis_names}
        fin = {a: v for a, v in taus.items() if math.isfinite(v) and v > 0.0}
        if len(fin) == 0:
            anisotropy_tau.append(None)
        elif len(fin) < 3:
            anisotropy_tau.append(float("inf"))
            n_unidirectional += 1
        else:
            tmin = min(fin.values())
            tmax = max(fin.values())
            a_val = tmax / tmin
            anisotropy_tau.append(a_val)
            finite_anis.append((a_val, thr_list[r]))
            best_a = min(axis_names, key=lambda a: (taus[a], a))
            fast_wins[best_a] += 1

        phis = [axes_out[a]["phi_eff"][r] for a in axis_names]
        p_max = max(phis)
        p_min = min(phis)
        if p_max <= 0.0:
            anisotropy_phi_eff.append(None)
        elif p_min <= 0.0:
            anisotropy_phi_eff.append(float("inf"))
        else:
            anisotropy_phi_eff.append(p_max / p_min)

    tc_by_axis = {a: axes_out[a]["percolation_threshold_Tc"] for a in axis_names}
    valid_tcs = [v for v in tc_by_axis.values() if v is not None]
    tc_spread = (max(valid_tcs) - min(valid_tcs)) if len(valid_tcs) == 3 else None
    mean_anis = (sum(v for v, _ in finite_anis) / len(finite_anis)) if finite_anis else None
    max_anis_pair = max(finite_anis, key=lambda pair: pair[0]) if finite_anis else None
    dom_axis = max(axis_names, key=lambda a: (fast_wins[a], -axes_out[a]["percolation_threshold_Tc"] if axes_out[a]["percolation_threshold_Tc"] is not None else -1e30)) if finite_anis else None

    return {
        "backend": chosen,
        "metric": metric_norm,
        "device_name": dev_name,
        "L": L,
        "n_thresholds": n_thr,
        "total_volumes_analyzed": 3 * n_thr,
        "pore_below": pore_below,
        "thresholds": thr_list,
        "axes": axes_out,
        "Tc_by_axis": tc_by_axis,
        "Tc_spread": tc_spread,
        "anisotropy_tau": anisotropy_tau,
        "anisotropy_phi_eff": anisotropy_phi_eff,
        "n_all3_spanning_thresholds": len(finite_anis),
        "n_unidirectional_thresholds": n_unidirectional,
        "mean_anisotropy_tau": mean_anis,
        "max_finite_anisotropy_tau": max_anis_pair[0] if max_anis_pair else None,
        "max_finite_anisotropy_threshold": max_anis_pair[1] if max_anis_pair else None,
        "dominant_fast_axis": dom_axis,
        "pack_ms": t_pack * 1000.0,
        "transpose_ms": t_trans_acc * 1000.0,
        "compute_ms": t_comp_acc * 1000.0,
        "total_ms": total_ms,
    }


def _tile_starts_1d(dim: int, tile_L: int, overlap: int = 0, cover_remainder: bool = False) -> List[int]:
    if tile_L < 2 or tile_L > dim:
        raise ValueError(f"tile_L={tile_L} must satisfy 2 <= tile_L <= dim ({dim})")
    step = tile_L - overlap
    if step <= 0:
        raise ValueError(f"overlap={overlap} must be < tile_L={tile_L}")
    starts = list(range(0, dim - tile_L + 1, step))
    if cover_remainder and (starts[-1] + tile_L < dim):
        starts.append(dim - tile_L)
    return starts


def analyze_microct_tiled(
    volume: object,
    shape: Tuple[int, int, int],
    tile_L: int = 128,
    thresholds: Optional[Sequence[float]] = None,
    pore_below: bool = True,
    backend: str = "auto",
    metric: str = "l1",
    overlap: int = 0,
    cover_remainder: bool = False,
    max_tiles: Optional[int] = None,
    max_iters: int = 4096,
    n_threads: int = 8,
    check_every: int = 16,
    cpu_backend: Optional[C99BitSliceBackend] = None,
    gpu_backend: Optional[OpenCLBitSliceBackend] = None,
) -> dict:
    """Tile a large or non-cubic 3D micro-CT scan `(Lx, Ly, Lz)` into even cubic subvolumes
    `(tile_L, tile_L, tile_L)` and compute volume-wide aggregated 64-threshold porosity &
    geodesic tortuosity statistics (`0` NumPy, pure stdlib + C99/OpenCL)."""
    arr, inferred = _normalize_grayscale_volume(volume)
    lx, ly, lz = (int(s) for s in (shape if shape is not None else inferred))  # type: ignore[misc]
    if len(arr) != lx * ly * lz:
        raise ValueError(f"Volume length {len(arr)} != {lx}*{ly}*{lz}")
    if tile_L < 4 or (tile_L & 1):
        raise ValueError(f"tile_L must be even and >= 4, got {tile_L}")
    if tile_L > min(lx, ly, lz):
        raise ValueError(f"tile_L={tile_L} exceeds min dimension of shape {(lx, ly, lz)}")

    if thresholds is None:
        vmin = float(min(arr))
        vmax = float(max(arr))
        thr_list = [vmin] * 64 if vmax <= vmin else [vmin + (vmax - vmin) * k / 63.0 for k in range(64)]
    else:
        thr_list = [float(t) for t in thresholds]
    n_thr = len(thr_list)

    xs = _tile_starts_1d(lx, tile_L, overlap=overlap, cover_remainder=cover_remainder)
    ys = _tile_starts_1d(ly, tile_L, overlap=overlap, cover_remainder=cover_remainder)
    zs = _tile_starts_1d(lz, tile_L, overlap=overlap, cover_remainder=cover_remainder)
    origins: List[Tuple[int, int, int]] = [(ox, oy, oz) for ox in xs for oy in ys for oz in zs]
    if max_tiles is not None and max_tiles > 0:
        origins = origins[:max_tiles]

    # Reuse initialized backend objects across all tiles so OpenCL compiles once!
    cpu = cpu_backend
    gpu = gpu_backend
    if sys.platform != "win32" and backend.lower() in ("auto", "cpu", "c99", "gpu"):
        if cpu is None:
            try:
                cpu = C99BitSliceBackend()
            except Exception:
                cpu = None
        if gpu is None and cpu is not None and (backend.lower() == "gpu" or (backend.lower() == "auto" and tile_L >= AUTO_GPU_MIN_L)):
            try:
                gpu = OpenCLBitSliceBackend()
            except Exception:
                gpu = None

    t_all = time.perf_counter()
    tile_results: List[dict] = []
    for origin in origins:
        sub, _ = crop_volume_3d(arr, (lx, ly, lz), tile_L, origin=origin)
        res = analyze_microct_64thresholds(
            sub,
            L=tile_L,
            thresholds=thr_list,
            pore_below=pore_below,
            backend=backend,
            metric=metric,
            max_iters=max_iters,
            n_threads=n_threads,
            check_every=check_every,
            cpu_backend=cpu,
            gpu_backend=gpu,
        )
        tile_results.append({"origin": origin, "result": res})
    dt_all_ms = (time.perf_counter() - t_all) * 1000.0

    k_tiles = len(tile_results)
    phi_tot_mean: List[float] = []
    phi_eff_mean: List[float] = []
    phi_eff_std: List[float] = []
    phi_dead_mean: List[float] = []
    phi_iso_mean: List[float] = []
    span_fraction: List[float] = []
    tau_geo_mean: List[float] = []

    for r in range(n_thr):
        pt = [tr["result"]["phi_tot"][r] for tr in tile_results]
        pe = [tr["result"]["phi_eff"][r] for tr in tile_results]
        pd = [tr["result"]["phi_dead"][r] for tr in tile_results]
        pi = [tr["result"]["phi_iso"][r] for tr in tile_results]
        sp = [1 if tr["result"]["spanned"][r] else 0 for tr in tile_results]
        taus = [tr["result"]["tortuosity"][r] for tr in tile_results if math.isfinite(tr["result"]["tortuosity"][r])]
        m_pe = sum(pe) / k_tiles
        v_pe = sum((x - m_pe) ** 2 for x in pe) / k_tiles
        phi_tot_mean.append(sum(pt) / k_tiles)
        phi_eff_mean.append(m_pe)
        phi_eff_std.append(math.sqrt(v_pe))
        phi_dead_mean.append(sum(pd) / k_tiles)
        phi_iso_mean.append(sum(pi) / k_tiles)
        span_fraction.append(sum(sp) / k_tiles)
        tau_geo_mean.append((sum(taus) / len(taus)) if taus else float("inf"))

    tcs = sorted(tr["result"]["percolation_threshold_Tc"] for tr in tile_results if tr["result"]["percolation_threshold_Tc"] is not None)
    med_tc = tcs[len(tcs) // 2] if tcs else None

    # Exact unique voxel coverage fraction (simple union of axis-aligned boxes when overlap==0 & !cover_remainder)
    cov_x = min(lx, len(xs) * tile_L) if overlap == 0 and not cover_remainder else lx
    cov_y = min(ly, len(ys) * tile_L) if overlap == 0 and not cover_remainder else ly
    cov_z = min(lz, len(zs) * tile_L) if overlap == 0 and not cover_remainder else lz
    vol_cov = min(1.0, (k_tiles * (tile_L ** 3)) / float(lx * ly * lz)) if (overlap == 0 and not cover_remainder) else (
        (cov_x * cov_y * cov_z) / float(lx * ly * lz)
    )

    first_res = tile_results[0]["result"]
    return {
        "backend": first_res["backend"],
        "device_name": first_res["device_name"],
        "volume_shape": (lx, ly, lz),
        "tile_L": tile_L,
        "tile_grid": (len(xs), len(ys), len(zs)),
        "n_tiles": k_tiles,
        "tile_origins": origins,
        "volume_coverage_fraction": vol_cov,
        "pore_below": pore_below,
        "thresholds": thr_list,
        "phi_tot_mean": phi_tot_mean,
        "phi_eff_mean": phi_eff_mean,
        "phi_eff_std": phi_eff_std,
        "phi_dead_mean": phi_dead_mean,
        "phi_iso_mean": phi_iso_mean,
        "span_fraction": span_fraction,
        "tau_geo_mean": tau_geo_mean,
        "tile_Tc_values": tcs,
        "median_Tc": med_tc,
        "min_Tc": tcs[0] if tcs else None,
        "max_Tc": tcs[-1] if tcs else None,
        "total_ms": dt_all_ms,
        "tile_summaries": [
            {
                "origin": tr["origin"],
                "Tc": tr["result"]["percolation_threshold_Tc"],
                "spanned_count": sum(tr["result"]["spanned"]),
                "total_ms": tr["result"]["total_ms"],
            }
            for tr in tile_results
        ],
    }


# ===========================================================================
# Pure-Stdlib 3D Pore Segmentation & 3D Viewer Export (`.vtk` & `.obj`)
# ===========================================================================

PORE_LABEL_NAMES: Dict[int, str] = {
    0: "solid",
    1: "effective",
    2: "dead_end",
    3: "isolated",
}


def segment_pores_3d(
    volume: object,
    shape: Tuple[int, int, int],
    threshold: float,
    pore_below: bool = True,
    periodic_xy: bool = True,
    axis: str = "z",
) -> array.array:
    """Segment a 3D grayscale volume at a single threshold `T` into exact 4-class pore labels:
      `0 = solid`, `1 = effective` (spanning inlet <-> outlet along `axis in ('x', 'y', 'z')`),
      `2 = dead_end` (one-sided), `3 = isolated` (closed bubble).

    100% pure Python stdlib (`0` NumPy, `0` C required); matches `analyze_microct_64thresholds`
    and `analyze_microct_anisotropy_3axis` voxel counts bit-for-bit when `periodic_xy=True`
    and `shape=(L, L, L)`! Returns flat C-order `array('B')` of length `Lx * Ly * Lz`.
    """
    ax = axis.lower().strip()
    if ax not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    arr, inferred = _normalize_grayscale_volume(volume)
    lx, ly, lz = (int(s) for s in (shape if shape is not None else inferred))  # type: ignore[misc]
    n = lx * ly * lz
    if len(arr) != n:
        raise ValueError(f"Volume length {len(arr)} != {lx}*{ly}*{lz}")

    thr = float(threshold)
    occ = bytearray(n)
    if pore_below:
        for i, v in enumerate(arr):
            if v <= thr:
                occ[i] = 1
    else:
        for i, v in enumerate(arr):
            if v >= thr:
                occ[i] = 1

    lyz = ly * lz
    per_x = periodic_xy and (ax != "x")
    per_y = periodic_xy and (ax != "y")
    per_z = periodic_xy and (ax != "z")

    def _bfs_from_face(high_side: bool) -> bytearray:
        vis = bytearray(n)
        q: deque[int] = deque()
        if ax == "z":
            zs = lz - 1 if high_side else 0
            for x in range(lx):
                bx = x * lyz
                for y in range(ly):
                    idx = bx + y * lz + zs
                    if occ[idx]:
                        vis[idx] = 1
                        q.append(idx)
        elif ax == "y":
            ys = ly - 1 if high_side else 0
            for x in range(lx):
                bxy = x * lyz + ys * lz
                for z in range(lz):
                    idx = bxy + z
                    if occ[idx]:
                        vis[idx] = 1
                        q.append(idx)
        else:  # ax == "x"
            xs = lx - 1 if high_side else 0
            bx = xs * lyz
            for y in range(ly):
                bxy = bx + y * lz
                for z in range(lz):
                    idx = bxy + z
                    if occ[idx]:
                        vis[idx] = 1
                        q.append(idx)

        while q:
            u = q.popleft()
            x = u // lyz
            rem = u - x * lyz
            y = rem // lz
            z = rem - y * lz
            # x neighbors
            if x > 0:
                v = u - lyz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            elif per_x and lx > 1:
                v = u + (lx - 1) * lyz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            if x + 1 < lx:
                v = u + lyz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            elif per_x and lx > 1:
                v = u - (lx - 1) * lyz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            # y neighbors
            if y > 0:
                v = u - lz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            elif per_y and ly > 1:
                v = u + (ly - 1) * lz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            if y + 1 < ly:
                v = u + lz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            elif per_y and ly > 1:
                v = u - (ly - 1) * lz
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            # z neighbors
            if z > 0:
                v = u - 1
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            elif per_z and lz > 1:
                v = u + (lz - 1)
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            if z + 1 < lz:
                v = u + 1
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
            elif per_z and lz > 1:
                v = u - (lz - 1)
                if occ[v] and not vis[v]:
                    vis[v] = 1
                    q.append(v)
        return vis

    wet_down = _bfs_from_face(False)
    wet_up = _bfs_from_face(True)
    labels = array.array("B", [0]) * n
    for i in range(n):
        if occ[i]:
            wd = wet_down[i]
            wu = wet_up[i]
            if wd and wu:
                labels[i] = 1  # effective (through-pore)
            elif wd or wu:
                labels[i] = 2  # dead_end
            else:
                labels[i] = 3  # isolated
    return labels


def resolve_critical_threshold_tc(
    volume: object,
    shape: Tuple[int, int, int],
    n_thresholds: int = 64,
    pore_below: bool = True,
    axis: str = "z",
    tc_offset: int = 0,
    backend: str = "auto",
    cpu_backend: Optional[C99BitSliceBackend] = None,
    gpu_backend: Optional[OpenCLBitSliceBackend] = None,
) -> Dict[str, Any]:
    """Auto-detect the critical percolation threshold `T_c` (plus optional discrete offset
    `tc_offset` along sorted thresholds) for a cubic 3D micro-CT volume along `axis`."""
    lx, ly, lz = shape
    if lx != ly or ly != lz:
        raise ValueError(f"--at-tc requires a cubic volume (L,L,L), got {shape} (pass --crop L)")
    arr, _ = _normalize_grayscale_volume(volume)
    vmin, vmax = float(min(arr)), float(max(arr))
    nt = max(1, min(64, int(n_thresholds)))
    thrs = [vmin] * nt if (vmax <= vmin or nt == 1) else [vmin + (vmax - vmin) * k / (nt - 1) for k in range(nt)]
    ax = axis.lower().strip()
    if ax == "z":
        res = analyze_microct_64thresholds(
            arr, L=lx, thresholds=thrs, pore_below=pore_below, backend=backend,
            cpu_backend=cpu_backend, gpu_backend=gpu_backend,
        )
        spanned = res["spanned"]
        used_be = res["backend"]
    else:
        res3 = analyze_microct_anisotropy_3axis(
            arr, L=lx, thresholds=thrs, pore_below=pore_below, backend=backend,
            cpu_backend=cpu_backend, gpu_backend=gpu_backend,
        )
        spanned = res3["axes"][ax]["spanned"]
        used_be = res3["backend"]

    order = sorted(range(nt), key=lambda r: thrs[r], reverse=(not pore_below))
    tc_pos: Optional[int] = None
    for pos, r in enumerate(order):
        if spanned[r]:
            tc_pos = pos
            break
    if tc_pos is None:
        raise ValueError(f"Volume never percolates along axis '{ax}' across {nt} thresholds [{vmin:.3g}..{vmax:.3g}]")
    sel_pos = max(0, min(nt - 1, tc_pos + int(tc_offset)))
    tc_idx = order[tc_pos]
    sel_idx = order[sel_pos]
    return {
        "axis": ax,
        "backend": used_be,
        "T_c": thrs[tc_idx],
        "T_c_index": tc_idx,
        "selected_threshold": thrs[sel_idx],
        "selected_index": sel_idx,
        "tc_offset": int(tc_offset),
        "n_thresholds": nt,
    }


def export_pores_vtk(
    path: Union[str, Path],
    labels: Union[array.array, bytes, bytearray, Sequence[int]],
    shape: Tuple[int, int, int],
    voxel_size: Union[float, Tuple[float, float, float]] = 1.0,
    binary: bool = False,
) -> Dict[str, Any]:
    """Export 3D segmented pore labels (`0=solid, 1=effective, 2=dead_end, 3=isolated`)
    as a standard Legacy VTK `STRUCTURED_POINTS` (`CELL_DATA`) file for ParaView, 3D Slicer,
    and Fiji/ImageJ (`100%` pure Python stdlib, `0` pip dependencies!)."""
    lx, ly, lz = (int(s) for s in shape)
    n = lx * ly * lz
    if len(labels) != n:
        raise ValueError(f"labels length {len(labels)} != {lx}*{ly}*{lz}")
    if isinstance(voxel_size, (int, float)):
        sx = sy = sz = float(voxel_size)
    else:
        sx, sy, sz = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))

    # Reorder C-order (x*ly*lz + y*lz + z) -> VTK Fortran cell order (x fastest, then y, then z)
    lyz = ly * lz
    vtk_cells = bytearray(n)
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    idx_out = 0
    for z in range(lz):
        for y in range(ly):
            base_yz = y * lz + z
            for x in range(lx):
                val = int(labels[x * lyz + base_yz]) & 0xFF
                vtk_cells[idx_out] = val
                counts[val] = counts.get(val, 0) + 1
                idx_out += 1

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# vtk DataFile Version 3.0\n"
        "SLM-BitSlice3D segmented 3D pores (0=solid, 1=effective, 2=dead_end, 3=isolated)\n"
        f"{'BINARY' if binary else 'ASCII'}\n"
        "DATASET STRUCTURED_POINTS\n"
        f"DIMENSIONS {lx + 1} {ly + 1} {lz + 1}\n"
        "ORIGIN 0.0 0.0 0.0\n"
        f"SPACING {sx:.6g} {sy:.6g} {sz:.6g}\n"
        f"CELL_DATA {n}\n"
        "SCALARS pore_class unsigned_char 1\n"
        "LOOKUP_TABLE default\n"
    ).encode("ascii")

    if binary:
        p.write_bytes(header + bytes(vtk_cells) + b"\n")
    else:
        # Emit compact ASCII rows (16 values per line)
        lines: List[str] = []
        row_w = 16
        for i in range(0, n, row_w):
            lines.append(" ".join(str(b) for b in vtk_cells[i : i + row_w]))
        p.write_bytes(header + ("\n".join(lines) + "\n").encode("ascii"))

    return {
        "path": str(p),
        "format": "vtk_binary" if binary else "vtk_ascii",
        "shape": (lx, ly, lz),
        "voxel_size": (sx, sy, sz),
        "counts": counts,
        "bytes": p.stat().st_size,
    }


# 6 directed unit-cube faces (dx, dy, dz, 4 corner offsets ordered CCW viewed from outside)
_VOXEL_FACES: Tuple[Tuple[int, int, int, Tuple[Tuple[int, int, int], ...]], ...] = (
    (-1, 0, 0, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    (+1, 0, 0, ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    (0, -1, 0, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    (0, +1, 0, ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    (0, 0, -1, ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    (0, 0, +1, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
)


def export_pores_obj(
    path: Union[str, Path],
    labels: Union[array.array, bytes, bytearray, Sequence[int]],
    shape: Tuple[int, int, int],
    voxel_size: Union[float, Tuple[float, float, float]] = 1.0,
    include_labels: Sequence[int] = (1, 2, 3),
) -> Dict[str, Any]:
    """Export exposed boundary surface voxel mesh of segmented pores as a Wavefront `.obj` file
    for Blender, Windows 3D Viewer, and MeshLab (`100%` pure Python stdlib, `0` pip deps!).

    - Emits ONLY exposed boundary faces where a voxel of class `L in include_labels` touches
      a neighbor with label `!= L` (or volume boundary), culling all interior faces.
    - Separates pore networks into named groups: `g effective`, `g dead_end`, `g isolated`.
    - Deduplicates shared grid vertices with exact 1-based Wavefront `.obj` indices.
    """
    lx, ly, lz = (int(s) for s in shape)
    n = lx * ly * lz
    if len(labels) != n:
        raise ValueError(f"labels length {len(labels)} != {lx}*{ly}*{lz}")
    if isinstance(voxel_size, (int, float)):
        sx = sy = sz = float(voxel_size)
    else:
        sx, sy, sz = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))

    wanted = tuple(int(c) for c in include_labels)
    wanted_set = set(wanted)
    lyz = ly * lz
    sy_v = lz + 1
    sx_v = (ly + 1) * sy_v

    vert_map: Dict[int, int] = {}
    vert_coords: List[Tuple[int, int, int]] = []
    faces_by_lbl: Dict[int, List[Tuple[int, int, int, int]]] = {c: [] for c in wanted}

    def get_vid(vx: int, vy: int, vz: int) -> int:
        key = vx * sx_v + vy * sy_v + vz
        vid = vert_map.get(key)
        if vid is None:
            vid = len(vert_coords) + 1  # Wavefront OBJ vertices are 1-indexed!
            vert_map[key] = vid
            vert_coords.append((vx, vy, vz))
        return vid

    for x in range(lx):
        bx = x * lyz
        for y in range(ly):
            bxy = bx + y * lz
            for z in range(lz):
                lbl = int(labels[bxy + z])
                if lbl not in wanted_set:
                    continue
                flist = faces_by_lbl[lbl]
                for dx, dy, dz, corners in _VOXEL_FACES:
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < lx and 0 <= ny < ly and 0 <= nz < lz:
                        if int(labels[nx * lyz + ny * lz + nz]) == lbl:
                            continue  # Internal face between identical-class voxels -> culled!
                    c0, c1, c2, c3 = corners
                    flist.append((
                        get_vid(x + c0[0], y + c0[1], z + c0[2]),
                        get_vid(x + c1[0], y + c1[1], z + c1[2]),
                        get_vid(x + c2[0], y + c2[1], z + c2[2]),
                        get_vid(x + c3[0], y + c3[1], z + c3[2]),
                    ))

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# SLM-BitSlice3D Wavefront OBJ surface voxel mesh (exposed boundary faces only)",
        f"# shape=({lx},{ly},{lz}) voxel_size=({sx:.6g},{sy:.6g},{sz:.6g})",
    ]
    for vx, vy, vz in vert_coords:
        lines.append(f"v {vx * sx:.6g} {vy * sy:.6g} {vz * sz:.6g}")

    faces_by_group: Dict[str, int] = {}
    total_faces = 0
    for c in wanted:
        gname = PORE_LABEL_NAMES.get(c, f"class_{c}")
        flist = faces_by_lbl[c]
        faces_by_group[gname] = len(flist)
        total_faces += len(flist)
        lines.append(f"g {gname}")
        for v1, v2, v3, v4 in flist:
            lines.append(f"f {v1} {v2} {v3} {v4}")

    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {
        "path": str(p),
        "format": "obj",
        "shape": (lx, ly, lz),
        "voxel_size": (sx, sy, sz),
        "n_vertices": len(vert_coords),
        "n_faces": total_faces,
        "faces_by_group": faces_by_group,
        "bytes": p.stat().st_size,
    }


# ===========================================================================
# Self-Contained Client Audit Reports (HTML5 + Inline Pure-Python SVG + MD)
# `0` matplotlib | `0` CDN | `0` JS | safe `html.escape`
# ===========================================================================

def _svg_polyline_pts(
    xs: Sequence[float],
    ys: Sequence[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px0: float,
    py0: float,
    pw: float,
    ph: float,
) -> str:
    dx = max(1e-12, x_max - x_min)
    dy = max(1e-12, y_max - y_min)
    pts: List[str] = []
    for xv, yv in zip(xs, ys):
        if not (math.isfinite(xv) and math.isfinite(yv)):
            continue
        sx = px0 + ((xv - x_min) / dx) * pw
        sy = py0 + (1.0 - max(0.0, min(1.0, (yv - y_min) / dy))) * ph
        pts.append(f"{sx:.1f},{sy:.1f}")
    return " ".join(pts)


def render_microct_curves_svg(res: Dict[str, Any], width: int = 860, height: int = 310) -> str:
    """Render pure-Python inline dual-panel vector `<svg>` of `phi(T)` & `tau(T)` across all 64 thresholds."""
    is_3axis = "axes" in res and isinstance(res["axes"], dict)
    is_tiled = "tile_L" in res and "phi_eff_mean" in res
    thrs: List[float] = [float(t) for t in res.get("thresholds", [])]
    if not thrs:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            '<text x="20" y="40" font-family="system-ui,sans-serif" font-size="13" fill="#475569">'
            "No threshold curve data available.</text></svg>"
        )

    t_min, t_max = min(thrs), max(thrs)
    if t_max <= t_min:
        t_max = t_min + 1.0

    # Extract porosity curves (phi_tot, phi_eff, phi_dead, phi_iso) & tortuosity series
    if is_3axis:
        ref_ax = res["axes"]["z"]
        phi_tot = [float(v) for v in ref_ax["phi_tot"]]
        phi_eff = [float(v) for v in ref_ax["phi_eff"]]
        phi_dead = [float(v) for v in ref_ax["phi_dead"]]
        phi_iso = [float(v) for v in ref_ax["phi_iso"]]
        tau_series = [
            ("tau_X", "#dc2626", [float(v) for v in res["axes"]["x"]["tortuosity"]]),
            ("tau_Y", "#16a34a", [float(v) for v in res["axes"]["y"]["tortuosity"]]),
            ("tau_Z", "#2563eb", [float(v) for v in res["axes"]["z"]["tortuosity"]]),
        ]
        tc_markers = [
            ("Tc_X", "#dc2626", res["Tc_by_axis"].get("x")),
            ("Tc_Y", "#16a34a", res["Tc_by_axis"].get("y")),
            ("Tc_Z", "#2563eb", res["Tc_by_axis"].get("z")),
        ]
    elif is_tiled:
        phi_tot = [float(v) for v in res.get("phi_tot_mean", [])]
        phi_eff = [float(v) for v in res.get("phi_eff_mean", [])]
        phi_dead = [float(v) for v in res.get("phi_dead_mean", [])]
        phi_iso = [float(v) for v in res.get("phi_iso_mean", [])]
        tau_vals = [float(v) if v is not None else float("inf") for v in res.get("tau_geo_mean", [])]
        tau_series = [("mean tau_Z", "#2563eb", tau_vals)]
        tc_markers = [("median Tc", "#2563eb", res.get("median_Tc"))]
    else:
        phi_tot = [float(v) for v in res["phi_tot"]]
        phi_eff = [float(v) for v in res["phi_eff"]]
        phi_dead = [float(v) for v in res["phi_dead"]]
        phi_iso = [float(v) for v in res["phi_iso"]]
        tau_series = [(f"tau_Z ({res.get('metric', 'l1')})", "#2563eb", [float(v) for v in res["tortuosity"]])]
        tc_markers = [("T_c", "#2563eb", res.get("percolation_threshold_Tc"))]

    # Panel geometry (Left: Porosity phi(T), Right: Geodesic Tortuosity tau(T))
    pw = 345.0
    ph = 205.0
    py0 = 42.0
    lx0 = 56.0
    rx0 = 485.0

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="Micro-CT porosity and tortuosity curves">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" rx="6"/>',
        f'<text x="{lx0}" y="24" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#0f172a">'
        "Porosity Sensitivity &phi;(T) (64 thresholds)</text>",
        f'<text x="{rx0}" y="24" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#0f172a">'
        f"Geodesic Tortuosity &tau;(T) [{html.escape(str(res.get('metric', 'l1')))}]</text>",
    ]

    # Left panel grid + axes (phi in [0, 1])
    for step in range(5):
        fv = step * 0.25
        gy = py0 + (1.0 - fv) * ph
        parts.append(f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="monospace" font-size="10" fill="#475569">{fv:.2f}</text>'
        )
    parts.append(f'<rect x="{lx0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.1"/>')
    parts.append(
        f'<text x="{lx0}" y="{py0 + ph + 16}" font-family="monospace" font-size="10" fill="#475569">T={t_min:.3g}</text>'
        f'<text x="{lx0 + pw}" y="{py0 + ph + 16}" text-anchor="end" font-family="monospace" font-size="10" fill="#475569">T={t_max:.3g}</text>'
    )

    for lbl_p, col_p, dash_p, vals_p in (
        ("phi_tot", "#64748b", "4,3", phi_tot),
        ("phi_eff", "#0284c7", "", phi_eff),
        ("phi_dead", "#d97706", "", phi_dead),
        ("phi_iso", "#94a3b8", "2,2", phi_iso),
    ):
        pts_s = _svg_polyline_pts(thrs, vals_p, t_min, t_max, 0.0, 1.0, lx0, py0, pw, ph)
        if pts_s:
            da = f' stroke-dasharray="{dash_p}"' if dash_p else ""
            sw = "2.2" if lbl_p == "phi_eff" else "1.5"
            parts.append(f'<polyline fill="none" stroke="{col_p}" stroke-width="{sw}"{da} points="{pts_s}"/>')

    # Vertical Tc markers on left panel
    for _, col_m, tc_v in tc_markers:
        if tc_v is not None and math.isfinite(float(tc_v)):
            tx = lx0 + ((float(tc_v) - t_min) / (t_max - t_min)) * pw
            parts.append(f'<line x1="{tx:.1f}" y1="{py0}" x2="{tx:.1f}" y2="{py0 + ph}" stroke="{col_m}" stroke-width="1.1" stroke-dasharray="3,3" opacity="0.75"/>')

    # Left panel legend
    leg_y = py0 + ph + 36
    for idx_l, (lbl_p, col_p) in enumerate((("phi_eff", "#0284c7"), ("phi_tot", "#64748b"), ("phi_dead", "#d97706"), ("phi_iso", "#94a3b8"))):
        lx_i = lx0 + idx_l * 84
        parts.append(f'<line x1="{lx_i}" y1="{leg_y}" x2="{lx_i + 16}" y2="{leg_y}" stroke="{col_p}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx_i + 20}" y="{leg_y + 3.5}" font-family="system-ui,sans-serif" font-size="10" fill="#334155">{lbl_p}</text>')

    # Right panel grid + axes (tau >= 1.0)
    finite_taus = [v for _, _, vs in tau_series for v in vs if math.isfinite(v)]
    if finite_taus:
        tau_lo = 1.0
        tau_hi = max(1.5, min(6.0, max(finite_taus) * 1.08))
    else:
        tau_lo, tau_hi = 1.0, 2.5

    for step in range(5):
        tv = tau_lo + (tau_hi - tau_lo) * (step / 4.0)
        gy = py0 + (1.0 - step / 4.0) * ph
        parts.append(f'<line x1="{rx0}" y1="{gy:.1f}" x2="{rx0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{rx0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-family="monospace" font-size="10" fill="#475569">{tv:.2f}</text>'
        )
    parts.append(f'<rect x="{rx0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.1"/>')
    parts.append(
        f'<text x="{rx0}" y="{py0 + ph + 16}" font-family="monospace" font-size="10" fill="#475569">T={t_min:.3g}</text>'
        f'<text x="{rx0 + pw}" y="{py0 + ph + 16}" text-anchor="end" font-family="monospace" font-size="10" fill="#475569">T={t_max:.3g}</text>'
    )

    if finite_taus:
        for lbl_t, col_t, vs_t in tau_series:
            pts_t = _svg_polyline_pts(thrs, vs_t, t_min, t_max, tau_lo, tau_hi, rx0, py0, pw, ph)
            if pts_t:
                parts.append(f'<polyline fill="none" stroke="{col_t}" stroke-width="2.0" points="{pts_t}"/>')
        for _, col_m, tc_v in tc_markers:
            if tc_v is not None and math.isfinite(float(tc_v)):
                tx = rx0 + ((float(tc_v) - t_min) / (t_max - t_min)) * pw
                parts.append(f'<line x1="{tx:.1f}" y1="{py0}" x2="{tx:.1f}" y2="{py0 + ph}" stroke="{col_m}" stroke-width="1.1" stroke-dasharray="3,3" opacity="0.75"/>')
    else:
        parts.append(
            f'<text x="{rx0 + pw / 2:.1f}" y="{py0 + ph / 2:.1f}" text-anchor="middle" '
            'font-family="system-ui,sans-serif" font-size="12" fill="#64748b">No percolating threshold (all tau = inf)</text>'
        )

    for idx_t, (lbl_t, col_t, _) in enumerate(tau_series):
        rx_i = rx0 + idx_t * 110
        parts.append(f'<line x1="{rx_i}" y1="{leg_y}" x2="{rx_i + 16}" y2="{leg_y}" stroke="{col_t}" stroke-width="2.2"/>')
        parts.append(f'<text x="{rx_i + 20}" y="{leg_y + 3.5}" font-family="system-ui,sans-serif" font-size="10" fill="#334155">{html.escape(lbl_t)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _format_opt_float(v: Any, fmt: str = ".4f") -> str:
    if v is None:
        return "n/a"
    fv = float(v)
    return "inf" if not math.isfinite(fv) else format(fv, fmt)


def render_microct_report_markdown(res: Dict[str, Any], sample_name: str = "microct_volume") -> str:
    """Render a self-contained client Markdown 3D micro-CT porosity & anisotropy report (`K-07`)."""
    is_3axis = "axes" in res and isinstance(res["axes"], dict)
    is_tiled = "tile_L" in res and "n_tiles" in res
    backend = str(res.get("backend", "auto"))
    device = str(res.get("device_name", backend))
    metric = str(res.get("metric", "l1"))
    tot_ms = float(res.get("total_ms", 0.0))

    lines: List[str] = [
        f"# SLM-BitSlice3D Micro-CT Porosity & Anisotropy Report — `{sample_name}`",
        "",
        f"- **Tool:** `slm-bitslice3d` `v{__version__}` (0 CUDA, 0 external runtime dependencies)",
        f"- **Backend / Device:** `{backend}` (`{device}`) | **Metric:** `{metric}` | **Elapsed:** `{tot_ms:.1f} ms`",
    ]
    if is_3axis:
        L = res.get("L")
        tc_m = res["Tc_by_axis"]
        lines.extend([
            f"- **Analysis Mode:** 3-Axis 64-Threshold Anisotropy (`{L}^3 x {res.get('total_volumes_analyzed', 192)}` volumes)",
            f"- **Mean Anisotropy Ratio `A_tau`:** `{_format_opt_float(res.get('mean_anisotropy_tau'), '.3f')}` | **Max `A_tau`:** `{_format_opt_float(res.get('max_anisotropy_tau'), '.3f')}` | **Dominant Fast Axis:** `{res.get('dominant_fast_axis')}`",
            "",
            "## 1. 3-Axis Percolation & Tortuosity Summary (`X / Y / Z`)",
            "",
            "| Axis | Critical `T_c` | Spanned (/64) | `phi_tot @ T_c` | `phi_eff @ T_c` | `phi_dead @ T_c` | `phi_iso @ T_c` | `tau @ T_c` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for ax in ("x", "y", "z"):
            ad = res["axes"][ax]
            tci = ad.get("percolation_threshold_index")
            sp_n = sum(1 for s in ad["spanned"] if s)
            n_thr_ax = len(ad["spanned"])
            if tci is not None:
                lines.append(
                    f"| **`{ax.upper()}`** | `{_format_opt_float(tc_m.get(ax), '.3g')}` | `{sp_n}/{n_thr_ax}` | "
                    f"`{ad['phi_tot'][tci]:.4f}` | `{ad['phi_eff'][tci]:.4f}` | `{ad['phi_dead'][tci]:.4f}` | "
                    f"`{ad['phi_iso'][tci]:.4f}` | `{_format_opt_float(ad['tortuosity'][tci], '.4f')}` |"
                )
            else:
                lines.append(f"| **`{ax.upper()}`** | `n/a` | `0/{n_thr_ax}` | — | — | — | — | `inf` |")
        lines.append("")
    elif is_tiled:
        lines.extend([
            f"- **Analysis Mode:** Tiled Volume `{res.get('volume_shape')}` -> `{res['n_tiles']}x {res['tile_L']}^3` tiles (`coverage={res['volume_coverage_fraction'] * 100.0:.1f}%`)",
            f"- **Tile `T_c` Spread:** min=`{_format_opt_float(res.get('min_Tc'), '.3g')}`, median=`{_format_opt_float(res.get('median_Tc'), '.3g')}`, max=`{_format_opt_float(res.get('max_Tc'), '.3g')}`",
            "",
        ])
    else:
        L = res.get("L")
        tci = res.get("percolation_threshold_index")
        sp_n = sum(1 for s in res["spanned"] if s)
        n_thr_s = len(res["spanned"])
        lines.extend([
            f"- **Analysis Mode:** Single-Axis (`Z`) 64-Threshold Sweep (`{L}^3`)",
            f"- **Critical Percolation Threshold `T_c`:** `{_format_opt_float(res.get('percolation_threshold_Tc'), '.4g')}` (`{sp_n}/{n_thr_s}` thresholds spanned)",
            "",
            "## 1. Key Threshold Sensitivity Samples",
            "",
            "| Index | Threshold `T` | Spanned | `phi_tot` | `phi_eff` | `phi_dead` | `phi_iso` | `tau_geo` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        nt = len(res["thresholds"])
        idxs = sorted({0, nt // 4, nt // 2, (3 * nt) // 4, nt - 1} | ({tci} if tci is not None else set()))
        for idx in idxs:
            lines.append(
                f"| `{idx}` | `{res['thresholds'][idx]:.4g}` | `{res['spanned'][idx]}` | "
                f"`{res['phi_tot'][idx]:.4f}` | `{res['phi_eff'][idx]:.4f}` | `{res['phi_dead'][idx]:.4f}` | "
                f"`{res['phi_iso'][idx]:.4f}` | `{_format_opt_float(res['tortuosity'][idx], '.4f')}` |"
            )
        lines.append("")

    lines.extend([
        "## Physical Scope Note",
        "",
        f"Measures shortest-path **geodesic tortuosity** (`metric={metric}`, zero diagonal wall tunneling) and exact connected/dead-end/isolated pore volume fractions. "
        "Diffusive Laplace tortuosity (`TauFactor`) and viscous Stokes permeability additionally depend on pore constriction cross-sections.",
        "",
    ])
    return "\n".join(lines)


def render_microct_report_html(res: Dict[str, Any], sample_name: str = "microct_volume") -> str:
    """Render a self-contained HTML5 client 3D micro-CT report with inline pure-Python SVG (`0` CDN/JS)."""
    e = html.escape
    sname = e(sample_name)
    is_3axis = "axes" in res and isinstance(res["axes"], dict)
    is_tiled = "tile_L" in res and "n_tiles" in res
    backend = str(res.get("backend", "auto"))
    device = str(res.get("device_name", backend))
    metric = str(res.get("metric", "l1"))
    tot_ms = float(res.get("total_ms", 0.0))
    svg_chart = render_microct_curves_svg(res)

    if is_3axis:
        tc_m = res["Tc_by_axis"]
        badge = f"3-AXIS 192 VOLS ({metric.upper()})"
        kpis = (
            f'<div class="kpi"><span>Volume</span><b>{res.get("L")}&sup3; &times; {res.get("total_volumes_analyzed", 192)}</b></div>'
            f'<div class="kpi"><span>T_c (X / Y / Z)</span><b>{e(_format_opt_float(tc_m.get("x"), ".3g"))} / {e(_format_opt_float(tc_m.get("y"), ".3g"))} / {e(_format_opt_float(tc_m.get("z"), ".3g"))}</b></div>'
            f'<div class="kpi"><span>Mean Anisotropy A_&tau;</span><b>{e(_format_opt_float(res.get("mean_anisotropy_tau"), ".3f"))}</b></div>'
            f'<div class="kpi"><span>Dominant Fast Axis</span><b>{e(str(res.get("dominant_fast_axis") or "n/a")).upper()}</b></div>'
            f'<div class="kpi"><span>Elapsed ({e(backend)})</span><b>{tot_ms:.1f} ms</b></div>'
        )
        ax_rows = []
        for ax in ("x", "y", "z"):
            ad = res["axes"][ax]
            tci = ad.get("percolation_threshold_index")
            sp_n = sum(1 for s in ad["spanned"] if s)
            n_thr_ax = len(ad["spanned"])
            if tci is not None:
                ax_rows.append(
                    f"<tr><td><strong>{ax.upper()}</strong></td><td>{e(_format_opt_float(tc_m.get(ax), '.4g'))}</td>"
                    f"<td>{sp_n}/{n_thr_ax}</td><td>{ad['phi_tot'][tci]:.4f}</td>"
                    f"<td><strong>{ad['phi_eff'][tci]:.4f}</strong></td><td>{ad['phi_dead'][tci]:.4f}</td>"
                    f"<td>{ad['phi_iso'][tci]:.4f}</td><td><strong>{e(_format_opt_float(ad['tortuosity'][tci], '.4f'))}</strong></td></tr>"
                )
            else:
                ax_rows.append(
                    f"<tr><td><strong>{ax.upper()}</strong></td><td>n/a</td><td>0/{n_thr_ax}</td>"
                    "<td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>inf</td></tr>"
                )
        table_sec = (
            "<h2>1. 3-Axis Percolation &amp; Geodesic Tortuosity Tensor (X / Y / Z)</h2>"
            "<table><thead><tr><th>Axis</th><th>Critical T_c</th><th>Spanned</th><th>&phi;_tot @ T_c</th>"
            "<th>&phi;_eff @ T_c</th><th>&phi;_dead @ T_c</th><th>&phi;_iso @ T_c</th><th>&tau; @ T_c</th></tr></thead>"
            f"<tbody>{''.join(ax_rows)}</tbody></table>"
        )
    elif is_tiled:
        badge = f"TILED {res['n_tiles']}x {res['tile_L']}^3"
        kpis = (
            f'<div class="kpi"><span>Volume Shape</span><b>{e(str(res.get("volume_shape")))}</b></div>'
            f'<div class="kpi"><span>Tiles / Coverage</span><b>{res["n_tiles"]} ({res["volume_coverage_fraction"] * 100.0:.1f}%)</b></div>'
            f'<div class="kpi"><span>Median T_c</span><b>{e(_format_opt_float(res.get("median_Tc"), ".4g"))}</b></div>'
            f'<div class="kpi"><span>T_c Range</span><b>{e(_format_opt_float(res.get("min_Tc"), ".3g"))}..{e(_format_opt_float(res.get("max_Tc"), ".3g"))}</b></div>'
            f'<div class="kpi"><span>Elapsed ({e(backend)})</span><b>{tot_ms:.1f} ms</b></div>'
        )
        table_sec = (
            "<h2>1. Tiled Volume Summary</h2>"
            f"<p>Aggregated across <strong>{res['n_tiles']}</strong> cubic <code>{res['tile_L']}^3</code> tiles "
            f"(coverage <code>{res['volume_coverage_fraction'] * 100.0:.1f}%</code>).</p>"
        )
    else:
        tci = res.get("percolation_threshold_index")
        sp_n = sum(1 for s in res["spanned"] if s)
        n_thr_s = len(res["spanned"])
        badge = f"64-THRESHOLD ({metric.upper()})"
        kpis = (
            f'<div class="kpi"><span>Volume</span><b>{res.get("L")}&sup3;</b></div>'
            f'<div class="kpi"><span>Critical T_c</span><b>{e(_format_opt_float(res.get("percolation_threshold_Tc"), ".4g"))}</b></div>'
            f'<div class="kpi"><span>Spanned Thresholds</span><b>{sp_n} / {n_thr_s}</b></div>'
            f'<div class="kpi"><span>&tau;_geo @ T_c</span><b>{e(_format_opt_float(res["tortuosity"][tci], ".4f") if tci is not None else "inf")}</b></div>'
            f'<div class="kpi"><span>Elapsed ({e(backend)})</span><b>{tot_ms:.1f} ms</b></div>'
        )
        nt = len(res["thresholds"])
        idxs = sorted({0, nt // 4, nt // 2, (3 * nt) // 4, nt - 1} | ({tci} if tci is not None else set()))
        s_rows = "".join(
            f"<tr><td>{idx}</td><td>{res['thresholds'][idx]:.4g}</td><td>{'YES' if res['spanned'][idx] else 'NO'}</td>"
            f"<td>{res['phi_tot'][idx]:.4f}</td><td><strong>{res['phi_eff'][idx]:.4f}</strong></td>"
            f"<td>{res['phi_dead'][idx]:.4f}</td><td>{res['phi_iso'][idx]:.4f}</td>"
            f"<td>{e(_format_opt_float(res['tortuosity'][idx], '.4f'))}</td></tr>"
            for idx in idxs
        )
        table_sec = (
            "<h2>1. Threshold Sensitivity Summary</h2>"
            "<table><thead><tr><th>Idx</th><th>Threshold T</th><th>Spanned</th><th>&phi;_tot</th>"
            "<th>&phi;_eff</th><th>&phi;_dead</th><th>&phi;_iso</th><th>&tau;_geo</th></tr></thead>"
            f"<tbody>{s_rows}</tbody></table>"
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>SLM-BitSlice3D Micro-CT Report — {sname}</title>\n"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:980px;margin:24px auto;padding:0 18px;color:#0f172a;background:#f8fafc;line-height:1.5}"
        ".card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:20px 24px;margin-bottom:18px}"
        ".hdr{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}"
        ".badge{display:inline-block;padding:6px 12px;border-radius:999px;font-weight:700;font-size:12px;color:#fff;background:#0369a1}"
        ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:14px 0}"
        ".kpi{background:#f1f5f9;border-radius:8px;padding:10px 12px}.kpi b{display:block;font-size:16px}.kpi span{font-size:12px;color:#475569}"
        "table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0}th,td{border:1px solid #cbd5e1;padding:7px 9px;text-align:left}th{background:#f1f5f9}"
        ".svg-box{overflow-x:auto;text-align:center;margin:14px 0;border:1px solid #e2e8f0;border-radius:8px;padding:8px;background:#fff}"
        "code{font-family:ui-monospace,Consolas,monospace;font-size:12px}"
        "</style>\n</head>\n<body>\n"
        '<div class="card">'
        f'<div class="hdr"><div><h1 style="margin:0;font-size:21px">SLM-BitSlice3D Micro-CT Audit Report</h1>'
        f'<div style="color:#475569;font-size:13px">Sample: <strong>{sname}</strong> &middot; '
        f'<code>slm-bitslice3d v{e(__version__)}</code> &middot; Backend: <code>{e(backend)}</code> ({e(device)}) &middot; 0 CUDA</div></div>'
        f'<span class="badge">{e(badge)}</span></div>'
        f'<div class="kpis">{kpis}</div>'
        f'<div class="svg-box">{svg_chart}</div>'
        + table_sec
        + f'<p style="color:#475569;font-size:12px;margin-top:16px"><strong>Physical Scope:</strong> '
        f"Shortest-path geodesic tortuosity (<code>metric={e(metric)}</code>, zero diagonal wall tunneling) and connected/dead-end/isolated pore fractions.</p>"
        "</div>\n</body>\n</html>\n"
    )


# ===========================================================================
# Standalone CLI (`slm-bitslice3d`: info, microct, export-3d, ising)
# ===========================================================================

def _parse_shape_arg(text: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not text:
        return None
    parts = [int(p.strip()) for p in re.split(r"[xX,]", text) if p.strip()]
    if len(parts) == 1:
        return (parts[0], parts[0], parts[0])
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid --shape {text!r} (expected L or Lx,Ly,Lz)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slm-bitslice3d",
        description=f"SLM-BitSlice3D (v{__version__}): Zero-CUDA 64-threshold & 3-axis (192-volume) 3D micro-CT CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version, platform, and available C99/OpenCL backends.")
    p_info.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ct = sub.add_parser("microct", help="Run 64-threshold (or 3-axis 192-volume) 3D micro-CT porosity & tortuosity analysis.")
    p_ct.add_argument("input", help="Path to 3D `.tif`/`.tiff`, `.npy`, or `.raw` volume.")
    p_ct.add_argument("--shape", default=None, help="Volume shape `Lx,Ly,Lz` (required for `.raw`).")
    p_ct.add_argument("--dtype", default=None, choices=("uint8", "uint16", "float32"), help="Voxel dtype (for `.raw`).")
    p_ct.add_argument("--endian", default="little", choices=("little", "big"), help="Byte order for `.raw`.")
    p_ct.add_argument("--crop", type=int, default=None, help="Centered cubic crop size L.")
    p_ct.add_argument("--tile", type=int, default=None, help="Tile large/non-cubic volume into cubic L^3 tiles.")
    p_ct.add_argument("--cover-remainder", action="store_true", help="Add flush-aligned edge tiles to cover 100%% of volume.")
    p_ct.add_argument("--anisotropy-3axis", action="store_true", help="Sweep all 3 orthogonal axes (X, Y, Z) x 64 thresholds (192 volumes) and report 3D anisotropy tensor A_tau(T).")
    p_ct.add_argument("--metric", default="l1", choices=("l1", "sws_579_11"), help="Geodesic tortuosity metric: fast 6-nbr 'l1' (default) or wall-safe 2-ring Euclidean Chamfer 'sws_579_11' (PF-03a).")
    p_ct.add_argument("--backend", default="auto", choices=("auto", "cpu", "c99", "gpu", "py"), help="Execution backend.")
    p_ct.add_argument("--n-thresholds", type=int, default=64, help="Number of thresholds in 1..64 (default 64).")
    p_ct.add_argument("--pore-above", action="store_true", help="Treat voxels >= T as pore instead of <= T.")
    p_ct.add_argument("--sample-name", default=None, help="Sample display name for client reports.")
    p_ct.add_argument("--report-html", type=Path, default=None, help="Write self-contained HTML5/SVG client micro-CT report.")
    p_ct.add_argument("--report-md", type=Path, default=None, help="Write self-contained Markdown client micro-CT report.")
    p_ct.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_exp = sub.add_parser("export-3d", help="Segment 3D pores at threshold T (or auto-detected critical T_c) and export `.vtk` and/or `.obj`.")
    p_exp.add_argument("input", help="Path to 3D `.tif`/`.tiff`, `.npy`, or `.raw` volume.")
    p_exp.add_argument("--threshold", type=float, default=None, help="Explicit grayscale segmentation threshold T.")
    p_exp.add_argument("--at-tc", action="store_true", help="Auto-detect critical percolation threshold T_c and export the critical 3D backbone.")
    p_exp.add_argument("--tc-offset", type=int, default=0, help="Discrete threshold steps above T_c when --at-tc is set (default 0 = exact T_c).")
    p_exp.add_argument("--n-thresholds", type=int, default=64, help="Number of thresholds used for --at-tc detection (default 64).")
    p_exp.add_argument("--axis", default="z", choices=("x", "y", "z"), help="Percolation flow axis for segmentation and --at-tc (default z).")
    p_exp.add_argument("--backend", default="auto", choices=("auto", "cpu", "c99", "gpu", "py"), help="Backend for --at-tc detection.")
    p_exp.add_argument("--out", required=True, help="Output file path (or stem when --format=both).")
    p_exp.add_argument("--format", default="both", choices=("vtk", "obj", "both"), help="3D export format.")
    p_exp.add_argument("--binary-vtk", action="store_true", help="Write compact binary Legacy VTK.")
    p_exp.add_argument("--voxel-size", type=float, default=1.0, help="Isotropic voxel edge length (default 1.0).")
    p_exp.add_argument("--shape", default=None, help="Volume shape `Lx,Ly,Lz` (required for `.raw`).")
    p_exp.add_argument("--dtype", default=None, choices=("uint8", "uint16", "float32"), help="Voxel dtype (for `.raw`).")
    p_exp.add_argument("--endian", default="little", choices=("little", "big"), help="Byte order for `.raw`.")
    p_exp.add_argument("--crop", type=int, default=None, help="Optional centered cubic crop size L before export.")
    p_exp.add_argument("--pore-above", action="store_true", help="Treat voxels >= T as pore instead of <= T.")
    p_exp.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_is = sub.add_parser("ising", help="Run 64-replica bit-sliced 3D Simple-Cubic Ising sweeps (Linux/WSL 2 C99/OpenCL).")
    p_is.add_argument("--L", type=int, default=16, help="Even cubic lattice size L >= 4.")
    p_is.add_argument("--sweeps", type=int, default=20, help="Number of Metropolis sweeps.")
    p_is.add_argument("--beta", type=float, default=0.2216546, help="Inverse temperature beta.")
    p_is.add_argument("--seed", type=int, default=20261229, help="PRNG seed.")
    p_is.add_argument("--backend", default="auto", choices=("auto", "cpu", "c99", "gpu"), help="Execution backend.")
    p_is.add_argument("--json", action="store_true", help="Emit JSON output.")

    args = parser.parse_args(argv)

    if args.command == "info":
        c99_ok = False
        gpu_ok = False
        gpu_dev: Optional[str] = None
        if sys.platform != "win32":
            try:
                C99BitSliceBackend()
                c99_ok = True
            except Exception:
                c99_ok = False
            if c99_ok:
                try:
                    gpu_dev = OpenCLBitSliceBackend().device_name
                    gpu_ok = True
                except Exception:
                    gpu_ok = False
        info = {
            "package": "slm-bitslice3d",
            "version": __version__,
            "platform": sys.platform,
            "auto_gpu_min_L": AUTO_GPU_MIN_L,
            "backends": {"py": True, "c99": c99_ok, "gpu": gpu_ok},
            "gpu_device": gpu_dev,
            "c_kernel_present": _C_SRC.is_file(),
            "cl_kernel_present": _CL_SRC.is_file(),
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"slm-bitslice3d {__version__} ({sys.platform}) | backends={info['backends']} | gpu={gpu_dev} | AUTO_GPU_MIN_L={AUTO_GPU_MIN_L}")
        return 0

    if args.command == "microct":
        vol, sh = load_volume_3d(args.input, shape=_parse_shape_arg(args.shape), dtype=args.dtype, endian=args.endian)
        if args.crop is not None:
            vol, sh = crop_volume_3d(vol, sh, args.crop)
        vmin, vmax = float(min(vol)), float(max(vol))
        nt = max(1, min(64, int(args.n_thresholds)))
        thrs = [vmin] * nt if (vmax <= vmin or nt == 1) else [vmin + (vmax - vmin) * k / (nt - 1) for k in range(nt)]
        sample_label = args.sample_name if args.sample_name else Path(args.input).stem
        if args.anisotropy_3axis:
            if args.tile is not None:
                raise SystemExit("Error: --anisotropy-3axis cannot be combined with --tile (use --crop L for cubic ROI)")
            if sh[0] != sh[1] or sh[1] != sh[2]:
                raise SystemExit(f"Error: non-cubic volume {sh} requires --crop L for --anisotropy-3axis")
            res = analyze_microct_anisotropy_3axis(
                vol, L=sh[0], thresholds=thrs, pore_below=(not args.pore_above), backend=args.backend, metric=args.metric
            )
            if args.report_md is not None:
                args.report_md.parent.mkdir(parents=True, exist_ok=True)
                args.report_md.write_text(render_microct_report_markdown(res, sample_name=sample_label), encoding="utf-8")
            if args.report_html is not None:
                args.report_html.parent.mkdir(parents=True, exist_ok=True)
                args.report_html.write_text(render_microct_report_html(res, sample_name=sample_label), encoding="utf-8")
            if args.json:
                print(json.dumps(res, indent=2, default=str))
            else:
                tc_m = res["Tc_by_axis"]
                ma = res["mean_anisotropy_tau"]
                ma_s = f"{ma:.3f}" if ma is not None else "n/a"
                print(
                    f"Micro-CT 3-Axis Anisotropy {sh[0]}^3 x {res['total_volumes_analyzed']} vols "
                    f"({res['backend']}, metric={res['metric']}, {res['device_name']}, {res['total_ms']:.1f} ms): "
                    f"T_c(X,Y,Z)=({tc_m['x']}, {tc_m['y']}, {tc_m['z']}) | mean A_tau={ma_s} | fast={res['dominant_fast_axis']}"
                )
        elif args.tile is not None:
            res = analyze_microct_tiled(
                vol, sh, tile_L=args.tile, thresholds=thrs, pore_below=(not args.pore_above),
                backend=args.backend, metric=args.metric, cover_remainder=args.cover_remainder,
            )
            if args.report_md is not None:
                args.report_md.parent.mkdir(parents=True, exist_ok=True)
                args.report_md.write_text(render_microct_report_markdown(res, sample_name=sample_label), encoding="utf-8")
            if args.report_html is not None:
                args.report_html.parent.mkdir(parents=True, exist_ok=True)
                args.report_html.write_text(render_microct_report_html(res, sample_name=sample_label), encoding="utf-8")
            payload = {k: v for k, v in res.items() if k != "tile_origins"}
            if args.json:
                print(json.dumps(payload, indent=2, default=str))
            else:
                print(
                    f"Tiled {sh} -> {res['n_tiles']}x {res['tile_L']}^3 ({res['backend']}, metric={args.metric}, {res['device_name']}, "
                    f"cov={res['volume_coverage_fraction']:.1%}, {res['total_ms']:.1f} ms) | median T_c={res['median_Tc']}"
                )
        else:
            if sh[0] != sh[1] or sh[1] != sh[2]:
                raise SystemExit(f"Error: non-cubic volume {sh} requires --crop L or --tile L")
            res = analyze_microct_64thresholds(
                vol, L=sh[0], thresholds=thrs, pore_below=(not args.pore_above), backend=args.backend, metric=args.metric
            )
            if args.report_md is not None:
                args.report_md.parent.mkdir(parents=True, exist_ok=True)
                args.report_md.write_text(render_microct_report_markdown(res, sample_name=sample_label), encoding="utf-8")
            if args.report_html is not None:
                args.report_html.parent.mkdir(parents=True, exist_ok=True)
                args.report_html.write_text(render_microct_report_html(res, sample_name=sample_label), encoding="utf-8")
            if args.json:
                print(json.dumps(res, indent=2, default=str))
            else:
                print(
                    f"Micro-CT {sh[0]}^3 ({res['backend']}, metric={res['metric']}, {res['device_name']}, {res['total_ms']:.1f} ms): "
                    f"spanned={sum(res['spanned'])}/{res['n_thresholds']}, T_c={res['percolation_threshold_Tc']}"
                )
        return 0

    if args.command == "export-3d":
        if args.threshold is None and not args.at_tc:
            parser.error("export-3d requires either --threshold T or --at-tc")
        vol, sh = load_volume_3d(args.input, shape=_parse_shape_arg(args.shape), dtype=args.dtype, endian=args.endian)
        if args.crop is not None:
            vol, sh = crop_volume_3d(vol, sh, args.crop)
        tc_meta: Optional[Dict[str, Any]] = None
        if args.at_tc:
            tc_meta = resolve_critical_threshold_tc(
                vol, sh, n_thresholds=args.n_thresholds, pore_below=(not args.pore_above),
                axis=args.axis, tc_offset=args.tc_offset, backend=args.backend,
            )
            sel_thr = float(tc_meta["selected_threshold"])
        else:
            sel_thr = float(args.threshold)
        labels = segment_pores_3d(vol, sh, threshold=sel_thr, pore_below=(not args.pore_above), axis=args.axis)
        out_p = Path(args.out)
        reports: Dict[str, Any] = {"shape": sh, "axis": args.axis, "threshold": sel_thr}
        if tc_meta is not None:
            reports["auto_tc"] = tc_meta
        if args.format in ("vtk", "both"):
            vtk_p = out_p if (args.format == "vtk" and out_p.suffix.lower() == ".vtk") else out_p.with_suffix(".vtk")
            reports["vtk"] = export_pores_vtk(vtk_p, labels, sh, voxel_size=args.voxel_size, binary=args.binary_vtk)
        if args.format in ("obj", "both"):
            obj_p = out_p if (args.format == "obj" and out_p.suffix.lower() == ".obj") else out_p.with_suffix(".obj")
            reports["obj"] = export_pores_obj(obj_p, labels, sh, voxel_size=args.voxel_size)
        if args.json:
            print(json.dumps(reports, indent=2))
        else:
            tc_s = f" (auto T_c={tc_meta['T_c']:.3g}, offset={tc_meta['tc_offset']})" if tc_meta is not None else ""
            print(
                f"Exported 3D pores {sh} axis={args.axis} @ T={sel_thr:.4g}{tc_s}: "
                + ", ".join(f"{k}={v['path']} ({v['bytes']} B)" for k, v in reports.items() if k in ("vtk", "obj"))
            )
        return 0

    if args.command == "ising":
        if sys.platform == "win32":
            print("Error: 64-replica C99/OpenCL 3D Ising backend requires Linux/WSL 2 with gcc/OpenCL.", file=sys.stderr)
            return 2
        cpu = C99BitSliceBackend()
        spins = cpu.random_bitplanes(args.L ** 3, 0.5, seed=args.seed)
        use_gpu = (args.backend == "gpu") or (args.backend == "auto" and args.L >= 32)
        dt_ms = 0.0
        used = "c99"
        if use_gpu:
            try:
                gpu = OpenCLBitSliceBackend()
                dt_ms = gpu.ising_sweeps(spins, args.L, args.sweeps, args.beta, args.seed) * 1000.0
                used = f"gpu ({gpu.device_name})"
            except Exception:
                if args.backend == "gpu":
                    raise
                t0 = time.perf_counter()
                cpu.ising_sweeps(spins, args.L, args.sweeps, args.beta, args.seed)
                dt_ms = (time.perf_counter() - t0) * 1000.0
        else:
            t0 = time.perf_counter()
            cpu.ising_sweeps(spins, args.L, args.sweeps, args.beta, args.seed)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        mags = cpu.ising_magnetization(spins, args.L)
        n_cells = float(args.L ** 3)
        mean_abs_m = sum(abs(m) / n_cells for m in mags) / 64.0
        out_is = {"L": args.L, "sweeps": args.sweeps, "beta": args.beta, "backend": used, "mean_abs_m": mean_abs_m, "time_ms": dt_ms}
        if args.json:
            print(json.dumps(out_is, indent=2))
        else:
            print(f"Ising {args.L}^3 x 64 rep ({args.sweeps} sw, beta={args.beta}, {used}): <|m|>={mean_abs_m:.4f} ({dt_ms:.2f} ms)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
