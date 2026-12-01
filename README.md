# NeoRTX Hybrid — NeoRIFE 1.5 + RIFE 4.26 / 4.25 Lite (`24 → 48 fps`)

Real-time, zero-GIL VapourSynth `2x` anime frame interpolation for **mpv** (`vo=gpu-next`) combining **NeoRIFE 1.5 (`vsmlrt.inference`)** and **RIFE v4.26 / v4.25 Lite (`vsmlrt.RIFEMerge`)** inside a pure C++ **Akarin** + **TensorRT** graph.

Tuned for **0-drop playback on 6 GB laptop GPUs** (tested on **RTX 3060 Laptop 75W** + **i7-11800H**, alongside `Anime4K`).

---

## Hybrid Architecture Overview

All frame classification, cadence scheduling, limb restraint, and lineart locking execute in VapourSynth's C++ filter graph (`akarin.PropExpr`, `akarin.Expr`, `akarin.Select`, `std.PlaneStats`) with **zero Python `FrameEval` callbacks**.

### Dual-Lane Split
1. **Main Lane (`1080p`, `t = 0.5`) — `RIFEMerge(426)`** *(optional `ModelID = 4251`, fallback `FallbackModelID = 4251` → `RIFE(multi=2)`)*
   - Handles full-rate `1s` motion (`frame n → n+1`) on an aspect-fitted `mod64` RGBH canvas with Spline36 resizing.
2. **Static / Cadence Lane (`832p`, variable `t`) — `NeoRIFE 1.5` (`vsmlrt.inference`)** *(automatic fallback → `RIFEMerge(426)` → `4251`)*
   - Runs the 7-channel `[clipa, clipb, mask]` FP16 ONNX graph (`input_name="input"`, `force_fp16=False`) on `2s` (`2`-holds), `3s` (`3`-holds), `4s`-bridged holds, subtle character micro-motion, orbit steps, mixed-cadence **Tsuke pans**, and `PanRouteTo832p` pan holds.
   - Uses Catmull-Rom down/up-scaling plus mild luma edge recovery (`StaticEdgeSharpen = 0.10`).

> **Recommended 6 GB Pairing:** `NeoRIFE 1.5` excels at subtle `2s`/`3s` character motion, while **RIFE 4.25 Lite (`ModelID = 4251`)** is the lightest and most stable on `1080p` `1s` motion. Set **`ModelID = 4251`** with **`NeoRIFELanes = "static"`** to combine both strengths.

---

## Hybrid Configuration Knobs

| Knob | Options | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `UseNeoRIFE` | `True \| False` | `True` | Enables NeoRIFE 1.5 ONNX inference via `vsmlrt.inference` |
| `NeoRIFELanes` | `"static" \| "main" \| "both" \| "off"` | `"static"` | `"static"` keeps 1 NeoRIFE engine in 6 GB VRAM; test `"main"` before `"both"` |
| `NeoRIFEPath` | Path string | `r"vs-plugins\models\55ai\NeoRIFE_v1_5_fp16_nogate.onnx"` | Resolved relative to script/parents or portable `mpv` root |
| `NeoRIFEInvertT` | `True \| False` | `False` | Flips NeoRIFE mask (`1.0 - x`) **post-limb-restraint**; `4.26`/`4251` fallback always receives uninverted `t` |
| `ModelID` | `426 \| 4251` | `426` | Non-Neo lane model & primary `RIFEMerge` fallback (`4251` recommended for max headroom) |
| `FallbackModelID` | `4251 \| 426 \| None` | `4251` | Secondary fallback if both NeoRIFE and `ModelID` fail to initialize |

- **Why `"static"` is the 6 GB default:** Engine initialization is sequential, but **VRAM residency is simultaneous**. `"both"` keeps two FP16 TensorRT engines and two CUDA graphs resident for the entire playback alongside `mpv`/`Anime4K`, plus TensorRT's builder memory peak while compiling the second engine.

---

## Cadence Schedules & Split Knobs

| Knob | Options | Default | Schedule / Behavior |
| :--- | :--- | :--- | :--- |
| `Static2s` | `"full" \| "balanced" \| "half" \| "off"` | `"full"` | `full` = 3 merges/draw (`0.25, 0.5, 0.75`) |
| `Static3s` | `"F5" \| "R4" \| "H2" \| "off"` | `"F5"` | `F5` = 5 merges/draw (`1/6, 2/6, 0.5, 4/6, 5/6`); `R4` = 4 steady (`0.2, 0.4, 0.6, 0.8`) |
| `TsukeMode` | `"S4" \| "F5"` | `"S4"` | `S4` = 4 merges/draw (`[0, 0.5(+1), 0, 0.25(+2), 0.5(+1), 0.75(+1)]`) |

- **`TsukeParallax = True`**: keeps `clipa = s0_2x` on Tsuke-pan runs to preserve sawtooth whip-and-ease timing (`False` = linear scroll).
- **Priority-Encoded Masks**: `RifeMergeMaskIdx` uses strict `? :` priority (`R3_2 > R3_0 > R2_1 > R2_0`) so overlapping predicates never sum or collide.

---

## GPU Budget Governor (Phase-Aligned)

With `StaticRifeMaxH = 832` (`1472×832`, `1.225 MP` padded):
- `F(5)` = `48.94 MP/s` | `F(3)` = `44.05 MP/s` | `R(4)` / `S(4)` = `39.15 MP/s`

- At `GpuBudgetMPs = 50.0` (`49.00 MP/s` ceiling), `832p F(5)` stays ungoverned (`48.94 <= 49.00`).
- If localized `3s` scenes drop frames with `LimbRestrain = 0.50` + `StaticLockChroma = True` + `Anime4K`, set **`GpuBudgetMPs = 48.0`** (`47.04 MP/s` ceiling) to engage `Budget3sGuard`:
  - **Tsuke pans** → `S(4)` (`39.2 MP/s`)
  - **Localized `3s` motion** → `R(4)` (`39.2 MP/s`)
  - **Plain `Pan3`** → phase-aligned `1/2` `F(5)` + `R(4)` (`44.0 MP/s`)
  - **`2s` holds** → full `F(3)` (`44.0 MP/s`)

Duty cycles align strictly to hold boundaries (`floor(N/3)` on `R3_0` inherited by `R3_1`/`R3_2`; `z.R2_0 * floor(N/2)` inherited by `R2_1`).

---

## Artifact & Lineart Protection

- **Per-Lane Retargeted `StaticLock` (`StaticLockMode = "both"`, `StaticLockChroma = True`)**
  - Locks stationary ink (`|y_a - y_b| <= 3.5`, 3×3 edge contrast `> 12.0`, auto-scaled for 8-bit/10-bit) and `U/V` chroma under the same mask.
  - Evaluated **per-lane before the mux**: the main lane tests `(n, n+1)` against `src_2x`; the static lane tests the exact retargeted `(RifeMergeAOft, RifeMergeBOft)` pair against the `AOft` donor **before** shifting `merge_prev`/`merge_next`, preventing frozen ink on held cels.
- **Fused `LimbRestrain = 0.50`**
  - Smoothsteps `t` on fast localized limb motion via an `1/8`-resolution luma proxy (`RestrainD0 = 16`, `RestrainD1 = 64`), automatically bypassed on pans (`RestrainPanCoverage = 0.25`), `TsukeHold`, `Run3S`, and `Run2S`.
- **Cut & Anti-PingPong Guards**
  - `misc.SCDetect(threshold=0.14)` + directional pan-inertia cut guard and `AntiPingPong1s` (`SkipStaticRife = True`).

---

## Requirements

- **mpv** (`vo=gpu-next`, `hwdec=no` or copy-back `hwdec`)
- **VapourSynth** with plugins:
  - `vsmlrt` + **TensorRT (`core.trt` or `core.trt_rtx`)**
  - `akarin` (`core.akarin`)
  - `misc` (`core.misc.SCDetect`, optional)
- **Models**:
  - `NeoRIFE_v1_5_fp16_nogate.onnx` placed at `vs-plugins\models\55ai\NeoRIFE_v1_5_fp16_nogate.onnx` (or update `NeoRIFEPath`)
  - RIFE `v4.26` (`426`) and/or `v4.25 Lite` (`4251`) models in `vsmlrt`'s models directory

---

## Quick Setup

1. Place `NeoRIFE_v1_5_fp16_nogate.onnx` at `vs-plugins\models\55ai\NeoRIFE_v1_5_fp16_nogate.onnx` inside your portable `mpv` folder (or set `NeoRIFEPath` to its full path).
2. Save the `.vpy` script into `portable_config/vs/` and load it in `mpv.conf`:
   ```ini
   vo=gpu-next
   hwdec=no
   vf=vapoursynth="~~/vs/NeoRTX-rife_v4.26-x2-rife_v2.vpy":buffered-frames=4:concurrent-frames=4
