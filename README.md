# K-07 Balík: `SLM-BitSlice3D` (`v1.3.1` — OpenCL GPU & C99 `sws_579_11` + 3-osá anizotropie + auto-`T_c` `.vtk`/`.obj` + klientské HTML5/SVG/MD reporty)

> **Stav zralosti:** **`A3` (`v1.3.1` — 3. samostatný PEP 621 balík v portfoliu!)** — `0` runtime závislostí, `0` NVIDIA CUDA, `0` `matplotlib`, `0` závislostí na `OrientedCells` / `SALT_3` / `sim/`.
> **Matice os:** `D1` · `SW-Škál` · `O3=3` · `O4=4/3` · `O5=4` · `O6=3` · `O7=T0/V0` · `O8=OSS-Magnet -> Service-Audit / B2B-OEM`

---

## 0. Samostatná instalace & CLI (`A3 v1.3.1`)

```bash
pip install --no-deps .
slm-bitslice3d --version
slm-bitslice3d info --json
slm-bitslice3d microct --help
slm-bitslice3d microct sample.tif --backend auto --metric l1 --json
slm-bitslice3d microct sample.tif --backend auto --metric sws_579_11 --json
slm-bitslice3d microct sample.tif --anisotropy-3axis --metric sws_579_11 --backend auto --report-html ct_report.html --report-md ct_report.md --json
slm-bitslice3d microct big_scan.tif --tile 128 --cover-remainder --report-html tiled_report.html --json
slm-bitslice3d export-3d sample.tif --at-tc --axis z --out pores_tc --format both --voxel-size 6.0
slm-bitslice3d export-3d sample.tif --threshold 8985 --out pores --format both --voxel-size 6.0
slm-bitslice3d ising --L 32 --sweeps 20 --backend gpu --json   # Linux / WSL 2 C99+OpenCL
```

- **Novinka `v1.3.0` — OpenCL 1.2 GPU (Intel Arc bez CUDA) & C99 akcelerace `metric="sws_579_11"` (`8,6×–11,0×` zrychlení proti `v1.2.0`, `0` bitových rozdílů `GPU == C99 == pure-Python`!):**
  - Vedle výchozího bleskového `metric="l1"` (`16 MB` RAM, `100 %` zpětná kompatibilita!) běží wall-safe euklidovský 2-ring bit-sliced Chamfer `metric="sws_579_11"` (`CLI --metric {l1,sws_579_11}`, přenos `PF-03a`) nově přímo v **OpenCL 1.2 GPU kernelu** (`percolation3d_sws579_11_seed_top` + `percolation3d_sws579_11_step`, `12` oddělených 16-MB kruhových VRAM bufferů nulovaných přímo v GPU bez 192-MB kopie z hostu, unit-stride `Z` koalescence `16×16`, exaktní hranice vlnoplochy $z_{\max}(t) = \min(L - 1, \lfloor t/5 \rfloor)$ a dynamická bitová maska `remaining_mask` odhazující dokončené prahy mezi dávkami!) i ve zrychleném C99/OpenMP jádru.
  - Zachovává **`100 %` bit-exact shodu `GPU == C99 == pure-Python` (`0` bit diffs!)**, **nulové diagonální tunelování přes 1-voxelové stěny** a **`100 %` identický `span_mask` a `T_c`**! Proti spojitému 2. řádovému Eikonalu `K-05 FMM2` na `L = 32³`: šikmý kanál `[1,1,1]` sražen z `+68,8 %` (`L1`) na **`4,60 % < 5 %`** (`sws_579_11`); kalandrovaný vzorek (`PF-03a B5`) z `+38,8 %` (`L1`) na **`0,81 % < 5 %`** (`sws_579_11`)!
  - **Formální Lean 4 důkaz (`[DOKÁZÁNO-LEAN-FYZIKA]`, `PF-07`):** Univerzální korektnost 50-krokové konvexní brány `SWS_579_11` je strojově dokázána v izolovaném Lean 4 modulu `WallSafeChamferAndBiot.lean` (**`17` `PURE` vět**, `0 sorry`, `0 native_decide`, `0` floatů, ověřeno přes `K-04 v1.2.1` za `7,84 s`): věty `sws579_11_zero_wall_tunneling`, `sws579_11_reachable_iff_sixReach` a `sws579_11_preserves_percolation_Tc` zaručují **100 % ekvivalenci dosažitelnosti (`SwsReach ↔ SixReach`) a přesnou invarianci perkolačního prahu `T_c` na libovolné 3D pórové masce `occ : ℤ³ → Bool`** (vč. šikmých 1-voxelových přepážek), a `sws579_11_euclidean_bounds` dokazuje `< 5 %` chybu proti euklidovské vzdálenosti nad přesným `ℚ` (oproti `> +73 %` nadhodnocení `L1` v `l1_diag3d_overestimates_gt_73pct`).
  - Na všech 3 reálných `192 × 128³` 3D X-ray CT skenech zrychlila `sws_579_11` fáze z **`31,9–61,3 s` (`v1.2.0` CPU)** na **`3,73–5,55 s` (`v1.3.0` Intel Arc GPU, celkem `5,90–9,26 s` vč. 3-osého `l1`!)** — **`8,55×–11,05×` celkově rychleji bez CUDA**!

- **Automatický výběr backendu (`backend="auto"`, pravidlo `TF-11`, `AUTO_GPU_MIN_L = 96`):** pro `L ≤ 64` (porézní perkolace) volí `C99/OpenMP` (bez režie host↔GPU synchronizace), pro `L ≥ 96` přepíná na **Intel Arc / AMD / NVIDIA OpenCL 2D-SLM GPU**; vždy lze ručně přepsat `--backend cpu|c99|gpu|py`.
- **Novinka `v1.1.0` — 3-osý 64-prahový tenzor anizotropie (`analyze_microct_anisotropy_3axis`, `--anisotropy-3axis`):** jediným bitovým pakováním + `O(L³)` OpenMP transpozicí `uint64` slov vyhodnotí **192 plných 3D objemů (`64` prahů × `3` osy `X/Y/Z`)** v jednom průchodu bez CUDA, vrátí kritické prahy `(T_c^X, T_c^Y, T_c^Z)`, složky geodetické tortuozity `(\tau_X, \tau_Y, \tau_Z)` a směrový poměr anizotropie $A_\tau(T) = \max(\tau_X,\tau_Y,\tau_Z)/\min(\tau_X,\tau_Y,\tau_Z)$ s určením nejrychlejší osy.
- **Dlaždicování velkých / nekubických skenů (`analyze_microct_tiled`):** rozřeže libovolný objem `(Lx, Ly, Lz)` (např. `478×352×480` nebo `200³`) na sudé krychle `64³`/`128³` s agregací $\phi_{\text{tot}}, \phi_{\text{eff}}, \phi_{\text{dead}}, \phi_{\text{iso}}, \tau_{\text{geo}}$ a rozptylu $T_c$ napříč celým objemem.
- **Čistě stdlib 3D export segmentovaných pórů (`segment_pores_3d(..., axis=...)`, `export_pores_vtk`, `export_pores_obj`, `export-3d --at-tc [--tc-offset N] [--axis x|y|z]`):**
  - **Auto-`T_c` kritická páteř (`--at-tc`):** jedním příkazem najde práh perkolace $T_c$ podél zvolené osy `x|y|z` a vyexportuje kritickou perkolační páteř bez ručního hádání prahu,
  - **`.vtk`** — Legacy VTK `STRUCTURED_POINTS` (`CELL_DATA`, ASCII i BINARY; `0=solid, 1=effective, 2=dead_end, 3=isolated`) pro **ParaView / 3D Slicer / Fiji**,
  - **`.obj`** — povrchová voxelová 3D síť Wavefront `.obj` s oddělenými skupinami **`g effective`**, **`g dead_end`**, **`g isolated`** a ořezem vnitřních stěn (vykresluje výhradně odkryté hraniční stěny mezi rozdílnými třídami — na reálném pískovci `86,6 %` úspora ploch!) pro **Blender / Windows 3D Viewer**.
- **Oprava `Z22 → v1.1.0`:** opraven neeskejpovaný znak `%` v `argparse` nápovědě (`100%% of volume.`), přidány offline CLI smoke testy (`info`, `microct --help`, `--anisotropy-3axis`, `export-3d --at-tc`) a verzovaný název `.so` cache (`_SO_PATH`) proti kolizím po upgradu.
- **Izolované ověření wheelu `v1.1.0` (Windows Py 3.14 `--target` i WSL 2 Py 3.12 `venv`, `--no-deps`, následně uklizeno, `0` artefaktů v gitu):**
  - **WSL 2 (`venv/bin/slm-bitslice3d 1.1.0`):** `info` (`c99=true, gpu=true`, `Intel(R) Graphics [0x7d55]`), `microct --help`, `microct --anisotropy-3axis --backend auto` (`192` objemů, `c99`, `T_c={x:220, y:220, z:50}`), `export-3d --at-tc --axis z` (`VTK 1 284 B`, `OBJ 881 B`) a `ising --L 32 --sweeps 20 --backend gpu` (`6,51 ms`) → **`100 % PASS`**.
  - **Windows (`python -m slm_bitslice3d`):** `1.1.0`, `info`, `microct --help`, `microct --anisotropy-3axis --backend cpu` (`192` objemů, `T_c={x:220, y:220, z:50}`) a `export-3d --at-tc --axis z` (`VTK 1 284 B`, `OBJ 956 B`) → **`100 % PASS`**.

---

## 1. Co tento nástroj řeší

Přenos architektury 1-kernelového **2D Shared Local Memory (SLM) OpenCL** a **64-replikového bit-slicingu (`uint64`)** (`OPT-15`, `OPT-31`) do přenositelného, zcela nezávislého enginu pro klasické modely 3D statistické fyziky na běžném notebooku s Intel/AMD iGPU (bez NVIDIA CUDA a bez `pip` balíků!):
1. **3D jednoduchý kubický Isingův model (`ising3d_checkerboard_slm` / `ising3d_bitsliced64_sweeps`):**
   - 64 nezávislých replik v jediném `uint64` slově, šachovnicový Metropolis (`L³/2` aktivních vláken = `0` parity divergence), bezvětvý 3-bitový *carry-save* sčítač 6 sousedů + 16-bitový bit-paralelní pravděpodobnostní komparátor nad SplitMix64 RNG.
   - `18×18` XY dlaždice v lokální paměti `__local ulong tile[324]` (`2 592 B` SLM!).
2. **3D jednoduchá kubická site perkolace + 1-průchodový 64-prahový 3D micro-CT analyzátor porozity & geodetické tortuozity (`load_volume_3d`, `load_tiff_3d`, `save_tiff_3d`, `crop_volume_3d`, `pack_grayscale_64thresholds`, `analyze_microct_64thresholds`, `percolation3d_step_tortuosity_slm` + in-place `4×`-SLM `percolation3d_step_inplace_slm`):**
   - Čistě stdlib loader `.npy` (`uint8`/`uint16`/`float32`), **3D / multi-page i ImageJ `.tif`/`.tiff`** (`struct` + `zlib`, Classic & BigTIFF, raw/LZW/DEFLATE/PackBits, `Predictor=2`, jasná `ValueError` pro nepodporované komprese typu JPEG) a surových `.raw` 3D objemů (LE/BE) + kubický ořez `crop_volume_3d` bez NumPy a `pip`!
   - V jediném GPU/C99 průchodu vrací kompletní 64-bodovou křivku citlivosti: $\phi_{\text{tot}}(T), \phi_{\text{eff}}(T), \phi_{\text{dead}}(T), \phi_{\text{iso}}(T), \tau_{\text{geo}}(T)$, `spanned(T)` a přesný práh perkolace $T_c$ (`0` bitových rozdílů C99/OpenMP ↔ Intel Arc OpenCL ↔ `64×` optimalizovaná sériová C99 FIFO fronta-BFS!).
   - **Paměťová koalescence `YZ` podél unit-stride osy `z` (`TF-07`):** přemapování 2D-SLM dlaždice `18×18` na řez `(y, z)` eliminuje `128 KB` aliasing při `L = 128` (`11,4×` zrychlení perkolace a až `15,5×` spolu s in-place `4×`-SLM Pass 2!).
3. **Exact `O(L)` streaming 3+1D spektrální analyzátor `S(k, ω)` (`StreamingStructureFactor3D` + `bitsliced64_project_planes_3dirs`, přenos `OPT-33`):**
   - Počítá přesné 3+1D dynamické strukturní faktory podél `(1,0,0)`, `(1,1,0)` a `(1,1,1)` v desítkách kilobajtů RAM místo gigabajtových 4D polí (`0` pip balíků!).

---

## 2. Přímo ověřené výsledky na WSL 2 + Intel Arc iGPU (`0x7d55`) proti publikovaným fyzikálním konstantám (`A2`)

Spuštění celé ověřovací, fyzikální a GPU benchmark sady (Linux / WSL 2):
```bash
python3 -B -W error benchmark_slm_bitslice3d.py
```

### Naměřené výsledky (WSL 2 Ubuntu `gcc 13.3.0` + `Intel(R) Graphics [0x7d55]`, `0` pip balíků)

1. **Test 1 — `100 %` bit-po-bitu shoda (`C99/OpenMP` ↔ `Intel Arc OpenCL 2D-SLM`):**
   - `L = 16³ × 64` i `L = 32³ × 64`: **Ising (`10` sweepů) = `0` bitových rozdílů**, **Perkolace (`35/64` a `43/64` spanned) = `0` bitových rozdílů**!
2. **Test 2 — Veřejný fyzikální benchmark #1: 3D Site Perkolace vs. Lorenz & Ziff (1998, *Phys. Rev. E* 57, 230, $p_c = 0.3116077$):**
   - `L = 64³`, **`128` nezávislých 3D realizací** na každý bod `p` (celý 7-bodový sken na Intel Arc iGPU za **`~1,2 s`**):
     - `p = 0,2700`: `0,0 %` · `p = 0,2900`: `0,0 %` · `p = 0,3050`: `10,9 %` (`L=32: 28,9 %`)
     - **`p = 0,3116`:** **`52,3 %`** (`L=32: 62,5 %` — ostrý průsečík přesně u publikovaného $p_c = 0.3116077$!)
     - `p = 0,3200`: `97,7 %` (`L=32: 89,1 %`) · `p = 0,3350`: `100,0 %`
3. **Test 3 — Veřejný fyzikální benchmark #2: 3D Ising vs. Ferrenberg, Xu & Landau (2018, *Phys. Rev. E* 97, 043301, $\beta_c = 0.2216546$):**
   - `L = 32³ × 64` paralelních replik, **`400` sweepů za `~39 ms`** na Intel Arc iGPU:
     - `β = 0,16` (paramagnetická): `<|m|> = 0,0100`, `U_4 = 0,0246`
     - **`β_c = 0,2216546` (kritický bod):** `<|m|> = 0,1869`, **`U_4 = 0,4740`** *(publikovaná univerzální 3D Ising hodnota $U_4^* \approx 0,4655$!)*
     - `β = 0,27` (feromagnetická): `<|m|> = 0,8387`, **`U_4 = 0,6666`** *(přesná limita $2/3$!)*
4. **Test 4 — Výkonnostní benchmark (`64` paralelních replik, 3D Ising) proti vektorizovanému `uint64` NumPy:**

| Mřížka `L³ × 64` | Sweepy | Vektorizovaný `uint64` NumPy | C99/OpenMP (8 vláken) | **Intel Arc OpenCL 2D-SLM (`YZ`)** | Zrychlení GPU vs. CPU / vs. NumPy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `16³ × 64` | `40` | — | `7,13–13,69 ms` (`0,77–1,47 Gupd/s`) | **`2,48–2,78 ms` (`3,78–4,24 Gupd/s`)** | `2,88×–4,93×` vs. C99 |
| `64³ × 64` | `20` | `~10 644 ms` (`0,0315 Gupd/s`) | `68,04–76,05 ms` (`4,41–4,93 Gupd/s`) | **`8,41–12,03 ms` (`27,89–39,92 Gupd/s`)** | **`6,32×–8,09×` vs. C99 · `~885–1 267×` vs. NumPy!** |
| `128³ × 64` | `10` | — | `270,9–320,5 ms` (`4,19–4,95 Gupd/s`) | **`29,11–31,53 ms` (`42,57–46,11 Gupd/s`)** | **`8,59×–10,52×` vs. C99 · `~1 350–1 464×` vs. NumPy!** |

- Falsifikační brána `K-07` (`≥ 50×` nad NumPy bez CUDA při `100 %` bitové přesnosti) překonána **téměř `30×`**!
5. **Test 6 — Exact `O(L)` streaming 3+1D `S(k, ω)` spektrální analyzátor (`OPT-33` přenos):**
   - Strojová přesnost proti hrubému 4D DFT (`L=8, T=16`, 3 směry × 2 harmonické): **`max_rel_err = 2,65e-15`**.
   - **`128³ × 64` kroků × `8` replik na Intel Arc iGPU:** naivní 4D `float64` pole = **`8,00 GB` RAM** → streaming = **`96,0 KB` RAM (`87 381×` nižší paměť!)** za **`~0,82 s`** (`GPU = 405–413 ms`, `C99 proj = 460–467 ms`); jasně rozlišuje kritické zpomalení u $\beta_c$ (`w_rms`: `1,0505 → 0,1457`, **`7,2×`** pokles; `S(k, 0)`: `10,6 → 19 714,6`, **`1 860×`** kritická opalescence!).
6. **Test 7 — 3D porézní média (`64³ × 64` objemů, po `YZ` koalescenci `3×` rychlejší!):**
   - Analytické kanály (`L=16`, `0` bit diffs C99↔GPU): přímý `τ = 1,0000`, meandr `τ = 1,4667` (`22/15`), rozklad `26 = eff(16) + dead(6) + iso(4)`.
   - `64³ × 64` objemů na Intel Arc GPU: **`22,7–133,2 ms`** (`0,35–2,08 ms/objem`, `φ = 0,80 → 0,32`: `τ = 1,034 → 2,677`).
7. **Test 8 — 1-průchodový 64-prahový 3D micro-CT analyzátor (poctivé srovnání *jablka s jablky* proti `64×` optimalizované `-O3` C99 FIFO frontě-BFS):**
   - **8A (I/O & bit-packing):** čistě stdlib `.npy` (`uint8`/`uint16`/`float32`) + `.raw` round-trip a `0` bitových rozdílů C99↔Python packeru.
   - **8B (Realistické 3D šedotónové elektrodové/porézní fantomy s PSF rozmazáním a šumem — `0` bitových rozdílů GPU == C99-OMP == `64×` Serial C99 FIFO-BFS na všech 64 prazích!):**

| 3D Micro-CT režim (`64` prahů) | `64×` Serial C99 FIFO-BFS | `1-Pass` C99/OpenMP | `1-Pass` Intel Arc GPU (`YZ`) | Zrychlení GPU vs. Serial C99 | Čas GPU / práh | Zjištěný práh $T_c$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`64³` kalandrovaná katoda (`T_c`)** | `149,4 ms` | **`70,0 ms`** (`2,14×`) | **`75,4 ms`** | **`1,98×`** | **`1,18 ms/práh`** | `131,2` (`34/64` span) |
| **`128³` kalandrovaná katoda (`T_c`)** *(nejtěžší fraktální páteř)* | `1 061,9 ms` | `1 389,8 ms` (`0,76×`) | **`636,7 ms`** *(dříve `9 929 ms`!)* | **`1,67×`** | **`9,95 ms/práh`** | `111,5` (`39/64` span) |
| **`128³` porézní elektroda / scaffold** | `3 343–3 855 ms` | `807,8–825,7 ms` (`4,05–4,77×`) | **`444,1–958,9 ms`** | **`3,49×–8,68×`** | **`6,94–14,98 ms/práh`** | `50,0` |

   - **Křivka citlivosti na `128³` katodě (`pack = 14,6 ms`):** `T=101,7`: neprochází (`φ_eff=0,0000`, `τ=∞`) → **`T_c = 111,5`** (`φ_tot=0,0739, φ_eff=0,0160, φ_dead=0,0395, φ_iso=0,0185, τ_geo=2,0394`) → `T=141,0` (`φ_eff=0,0945, τ_geo=1,5512`) → `T=205,0` (`φ_eff=0,4341, τ_geo=1,1732`).
8. **Test 9 (`--with-public`) — Živá validace na 3 skutečných fyzických 3D X-ray micro/nano-CT skenech (Zenodo `CC-BY-4.0`, cache mimo git, `0` bitových rozdílů!):**
   ```bash
   python3 -B -W error benchmark_slm_bitslice3d.py --with-public
   ```

| Fyzický vzorek (DOI, přístroj, voxel) | Formát & tvar | `L³` výřez | `64×` Serial C99 | `1-Pass` C99 | **`1-Pass` Intel Arc GPU** | GPU/Ser (`ms/práh`) | Práh $T_c$ (`span`) | Ukázka fyzické křivky (`128³`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Bentheimer Sandstone** (`10.5281/zenodo.5542624`, Zeiss Xradia Versa 510, `6 µm/vox`, lit. $\phi=0,223$) | `.raw` `u16 LE` `225³` (`22,8 MB`) | `64³` / **`128³`** | `344,7` / `2 008,4 ms` | `155,4` / `1 270,8 ms` | **`125,1`** / **`825,0 ms`** | **`2,75×`** (`1,96`) / **`2,43×`** (`12,89`) | `7 001` (`60/64`) | `T=6 829` neprochází → `T_c=7 001` (`φ=0,055, τ=1,598`) → `T=8 295` (`φ_eff=0,163, τ=1,158`) |
| **Li-ion Battery Cathode** (`10.5281/zenodo.12633623`, *Nat. Commun.* 2025, `128 nm/vox`) | **3D `.tif`** `u8` `478×352×480` (`80,8 MB`, load `280 ms`!) | `64³` / **`128³`** | `407,4` / `2 276,3 ms` | `130,2` / `1 491,7 ms` | **`89,6`** / **`826,8 ms`** | **`4,55×`** (`1,40`) / **`2,75×`** (`12,92`) | **`67,7`** (`42/64`) | `T=61,6` neprochází (`φ_iso=0,034`) → `T_c=67,7` (`φ_eff=0,051, τ=1,827`) → `T=113,9` (`φ_eff=0,257, τ=1,142`) |
| **KFoam Graphite Foam** (`10.5281/zenodo.3532935`, Manchester XCT, *Carbon* 2018) | 200× 2D `.tif` ZIP `200³` (`5,8 MB`) | `64³` / **`128³`** | `483,3` / `4 313,1 ms` | **`120,6`** / `2 229,4 ms` | `354,0` / **`1 146,2 ms`** | `1,37×` (`5,53`) / **`3,76×`** (`17,91`) | **`15,1`** (`50/64`) | `T=14,4` neprochází → `T_c=15,1` (`φ=0,174, τ=1,953`) → `T=16,9` (`φ_eff=0,370, τ=1,276`, srov. ImageJ `~1,18–1,26`) |

   - **Bitová identita na všech 3 skutečných skenech:** **`0` bitových rozdílů** mezi Intel Arc OpenCL `YZ`, C99/OpenMP a `64×` Serial C99 FIFO-BFS na všech 64 prazích u `64³` i `128³`. Na `64³` porazil 8-vláknový C99/OpenMP GPU **na všech 3 reálných skenech** (`78,1 vs 87,9 ms`, `70,6 vs 89,8 ms`, `75,0 vs 82,8 ms`), zatímco na `128³` vítězí GPU (`674 vs 1 252 ms` na Li-ion, `714 vs 1 657 ms` na KFoam = **`5,69×` vs. Serial C99!**), čímž přímo ověřil pravidlo `AUTO_GPU_MIN_L = 96` (`TF-11`).
   - **Nové `A3 v1.1.0` ověření na všech 3 skutečných X-ray CT skenech (`192 × 128³` 3-osý tenzor anizotropie + auto-`T_c` export, `0` bitových rozdílů GPU == C99!):**

| Fyzický vzorek (`192 × 128³` = `64` prahů × `X/Y/Z`) | `C99/OpenMP` | **`Intel Arc GPU` (`trans`)** | Zrychlení GPU/C99 | $T_c(X, Y, Z)$ | $A_\tau$ prům. / max (`fast`) | Auto-`T_c` `32³` export (`/tmp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Bentheimer Sandstone** (`6 µm/vox`) | `4,28 s` | **`2,00 s`** (`36,8 ms`) | **`2,14×`** | `(7087,3; 7087,3; 7001,1)` | `1,077` / `1,554` (`z`) | `T_c=8715,2` → `VTK 33 035 B (eff=5801)`, `OBJ 162 686 B (4 840 stěn)` |
| **Li-ion Cathode** (`128 nm/vox`, kalandrovaná!) | `5,40 s` | **`2,44 s`** (`45,2 ms`) | **`2,22×`** | **`(64,7; 64,7; 67,7)`** | `1,038` / `1,125` (`x`) | `T_c=64,8` → `VTK 33 047 B (eff=2217)`, `OBJ 340 453 B (8 408 stěn)` |
| **KFoam Graphite Foam** (`200³`) | `6,11 s` | **`2,36 s`** (`45,2 ms`) | **`2,59×`** | `(15,1; 15,1; 15,1)` | `1,029` / `1,246` (`y`) | — |

     - Na skutečné 128 nm **Li-ion katodě** odhalil 3-osý sken přímo fyzikální kalandrovací anizotropii napříč osou `Z` ($T_c^Z = 67,7 > T_c^{X,Y} = 64,7$), kompletních `192` objemů `128³` za **`2,44 s`** na iGPU bez CUDA (`0` bitových rozdílů oproti C99)!
   - **Nové `A3 v1.3.0` ověření (`PF-03a` / `Z36` — OpenCL GPU vs. optimalizované C99 vs. `v1.2.0` CPU `metric="sws_579_11"` na všech 3 skutečných 3D X-ray CT skenech, `192 × 128³`, `192 MB` VRAM/RAM, **`0` bitových rozdílů `GPU == C99`**, `T_c`, `span_mask` i $(\tau_X, \tau_Y, \tau_Z)$ `100 %` identické!):**

| Fyzický 3D X-ray CT (`192 × 128³`) | Referenční práh | `L1` $\tau(X, Y, Z)$ | **`sws_579_11` Eukl. $\tau(X, Y, Z)$** (`0` diff!) | PŘED `v1.2.0` C99 | PO `v1.3.0` C99 (`tot`) | **PO `v1.3.0` Intel Arc GPU (`tot`)** | Zrychlení GPU vs. `v1.2.0` / `v1.3.0` C99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bentheimer Sandstone** | `T[13] = 7 777,5` | `(1,260; 1,362; 1,165)` | **`(1,063; 1,118; 1,044)`** | `31,91 s` | `14,12 s` (`18,52 s`) | **`3,73 s`** (`5,90 s`) | **`8,55×`** / `3,78×` |
| **Li-ion Battery Cathode** | `T[30] = 92,4` | `(1,197; 1,213; 1,260)` | **`(1,043; 1,046; 1,061)`** | `45,49 s` | `28,66 s` (`37,81 s`) | **`5,07 s`** (`8,33 s`) | **`8,97×`** / `5,65×` |
| **KFoam Graphite Foam** | `T[22] = 18,0` | `(1,118; 1,079; 1,094)` | **`(1,024; 1,017; 1,019)`** | `61,28 s` | `38,17 s` (`45,72 s`) | **`5,55 s`** (`9,26 s`) | **`11,05×`** / `6,88×` |

     - Odstraněno systematické `+10–25 %` manhattanské nadhodnocení na reálných pórech **za `3,73–5,55 s` (GPU `sws_579_11`)** bez CUDA, bez ztráty jediného bitu `span_mask`/`T_c` a bez diagonálního tunelování přes 1-voxelové stěny!
   - **Předchozí `v1.0.0` ověření dlaždicování velkých/nekubických objemů (`analyze_microct_tiled`):**
     - **Li-ion katoda (`478×352×480` → `6× 128³`, `backend="auto"` → `gpu`):** `3 718 ms` celkem (`620 ms/dlaždice`), `tile T_c = [0,0..40,0]` (okamžitě odhalí okrajové dlaždice zasahující mimo válcový vzorek!).
     - **KFoam (`200³` → `8× 64³`, `backend="auto"` → `c99` dle `TF-11`):** `720 ms` celkem (`90 ms/dlaždice`), uniformní `tile T_c = [15,1..16,2]`, medián `15,1`.
   - **Upřímné slabiny odhalené přímo na fyzických skenech:**
     1. **Dlaždicování vs. globální propojení přes hranice dlaždic:** `analyze_microct_tiled` nyní pokryje libovolně velké/nekubické objemy, ale perkolace každé dlaždice je lokální v rámci daného bloku `tile_L³`.
     2. **Úzká 8-bitová kvantizace (`KFoam` šedotóny v `[14..33]`):** jediný šedotónový stupeň skokově přepne porozitu ze `4 %` na `17 %`.
     3. **6-sousední manhattanská $\tau_{\text{geo}}$ vs. difuzní/euklidovská tortuozita:** dává správný řád (`1,28` vs. ImageJ `1,18–1,26`), ale nenahrazuje `TauFactor` pro Laplaceovu difuzi.
   - **Verdikt brány `A3`:** **SPLNĚNO — 3. plný samostatný `A3` balík (`v1.3.0`)!**

---

## 3. Upřímné okrajové podmínky a limity selhání (Test 5)

1. **Limit 5A (16-bitový práh pravděpodobnosti při kryogenních teplotách $\beta > 2,8$):** Při $\beta = 3,0$ je $e^{-4\beta} = 6,14 \times 10^{-6} < 2^{-16}$, takže 16-bitový komparátor zaokrouhlí $p_4$ na `0` (zmrazí vzácné fluktuace — pro kryogenní režim $\beta > 2,5$ nutný 32-bitový komparátor).
2. **Limit 5B (Kontrakt sudého `L`):** Periodická 3D šachovnice vyžaduje sudé `L ≥ 4` (liché `L = 17` je bezpečně odmítnuto runtime stráží `rc = -1`).
3. **Limit 5C (Malé mřížky a rozsah domény):** Na `16³` sráží GPU launch režie efektivitu z `35,8–38,6` na `3,6–3,9 Gupd/s`; `BitSliced64` exceluje výhradně na binárních/malostavových mřížkových modelech (Ising, Potts, perkolace, CA), nikoli na spojitých `float64` PDE. C99/OpenCL runtime cílí na Linux/WSL 2 (binárka `.so` se kompiluje do `/tmp/`, 0 binárek v repozitáři).
4. **Limit 5D (Geodetická tortuozita `l1` / `sws_579_11` vs. difuzní / viskózní tortuozita typu `TauFactor`):** Výchozí `metric="l1"` počítá nejrychlejší 6-sousední manhattanskou geodetickou tortuozitu (`16 MB` RAM, u šikmých trubic až $\sqrt{3}\times$ nadhodnocení); volitelný **`metric="sws_579_11"` (`v1.3.0`)** sráží euklidovskou chybu šikmých kanálů pod **`< 5 %`** (`0,81–4,60 %` vs. `K-05 FMM2`) bez diagonálního tunelování a na Intel Arc OpenCL GPU běží za **`3,73–5,55 s`** (`192 × 128³`, `192 MB` VRAM, `8,6×–11,0×` zrychlení oproti `v1.2.0` CPU!). Oba režimy měří čistě **geodetickou (nejkratší pórovou) tortuozitu** — nikoli difuzní Laplaceovu tortuozitu ($\nabla^2 c = 0$, `TauFactor`) ani viskózní Stokesův odpor úzkých hrdel!

---

## 4. Struktura souborů

- [slm_bitslice3d.c](slm_bitslice3d.c) — C99 + OpenMP jádra (`ising3d_bitsliced64_sweeps`, `percolation3d_bitsliced64_flood`, `percolation3d_bitsliced64_porous_metrics`, `percolation3d_bitsliced64_sws579_11` s `z_limit` + `remaining_mask`, `transpose_u64_axis_to_z`, `bitsliced64_project_planes_3dirs`, 64-prahové LUT packery `pack_{u8,u16,f32}_64thresholds`, sériová FIFO-BFS reference `percolation3d_serial_64thresholds_bfs` a generátor 3D micro-CT fantomu).
- [slm_bitslice3d.cl](slm_bitslice3d.cl) — `YZ` unit-stride koaleskované OpenCL 1.2 2D-SLM GPU kernely (`ising3d_checkerboard_slm`, `percolation3d_step_slm`, `percolation3d_step_tortuosity_slm`, in-place `4×`-SLM `percolation3d_step_inplace_slm`, `percolation3d_sws579_11_seed_top` & `percolation3d_sws579_11_step`).
- [slm_bitslice3d.py](slm_bitslice3d.py) — čistě stdlib `ctypes` runtime (`__version__ = "1.3.1"`), `StreamingStructureFactor3D`, `.npy`/`.raw`/3D `.tif` loader (`load_volume_3d`), `select_microct_backend` (`TF-11` `AUTO_GPU_MIN_L=96`), `analyze_microct_64thresholds`, `analyze_microct_anisotropy_3axis`, `analyze_microct_tiled`, `resolve_critical_threshold_tc`, `segment_pores_3d` (osa `x|y|z`), `export_pores_vtk`, `export_pores_obj`, pure-Python klientské HTML5/SVG/MD reporty a samostatné CLI `slm-bitslice3d`.
- [pyproject.toml](pyproject.toml), [LICENSE](LICENSE), [py.typed](py.typed), [CITATION.cff](CITATION.cff), [.github/workflows/ci.yml](.github/workflows/ci.yml) — samostatný PEP 621 `A3 v1.3.1` balík (`0` runtime závislostí) s bundlovanými C99/OpenCL kernely přes `[tool.setuptools.package-data]` (`slm_bitslice3d_kernels/`) a GitHub Actions CI.
- [benchmark_slm_bitslice3d.py](benchmark_slm_bitslice3d.py) — bitová shoda, 2 veřejné fyzikální benchmarky (`p_c`, `β_c`), GPU škálování, `O(L)` 3+1D FFT, 3D porézní tortuozita, 64-prahové 3D micro-CT, 3-osý tenzor anizotropie (`Test 8C`), offline CLI smoke testy, dlaždicování, `.vtk`/`.obj` export (vč. `--at-tc`) a `--with-public` 3× fyzický 3D X-ray CT.
