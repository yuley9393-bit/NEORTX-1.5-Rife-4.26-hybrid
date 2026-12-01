# NeoRIFE 1.5 + RIFE 4.26 Hybrid Cadence Interpolation (VapourSynth / TensorRT / mpv)

Real-time, cadence-aware anime frame interpolation for **VapourSynth** + **TensorRT (`vsmlrt`)** + **mpv**, combining:

- **NeoRIFE 1.5 neural interpolation** (`NeoRIFE_v1_5_fp16_nogate.onnx`) on the **1s main lane (`1080p`)** for sharp `t = 0.5` motion.
- **RIFE 4.26 cadence orchestration** (`RIFEMerge`, Model `426`) on the **2s/3s static & pan lane (`832p`)** for linear arbitrary-`t` interpolation (`0.25/0.75`, `1/6..5/6`, `0.2..0.8`, `1/3..2/3`).
- **Custom Tsuke-pan temporal scheduling** (`TsukePanCadence`) + **4s bridging** (`Bridge4s`), **orbit-step cadence**, and **automatic GPU MP/s budget governors** (`Budget3sGuard` / `Budget2sGuard`).

Tuned for **0-drop 47.952 fps → 60 Hz (`tscale=sphinx`) playback** on a **75W 6 GB RTX 3060 Laptop** running `mpv` (`gpu-next` / `d3d11`, `hwdec=qsv-copy`, `video-sync=display-resample`, and `Anime4K 1440p`).

---

## Architecture Overview

| Lane / Stage | Resolution | Backend / Model | Role |
| :--- | :--- | :--- | :--- |
| **1s Main Lane** | `1920×1080` (`1920×1088` mod-64) | `NeoRIFE_v1_5_fp16_nogate.onnx` (`vsmlrt.inference`, `t = 0.5`) | Fast action, `1s` motion (`IsMove` / `IsRun1s` / `IsFast`), `24.0 inf/s` |
| **2s / 3s Static & Pan Lane** | `1472×832` (aspect-fit `1472×828`) | `RIFEMerge` (`ModelID = 426`) | `2s` (`full`), `3s` (`balanced` `R(4)`/`S(4)`/`F(5)`), `PanRouteTo832p`, `4s` bridge, orbit steps |
| **Cadence & Cut Detection** | `128×72` `GRAYS` + `misc.SCDetect` | `akarin.PropExpr` + `akarin.Select` | Exclusive `IsDup` / `IsStep`, motion inertia cut guard, `TsukeMix` pulse detector |

### Why Hybrid (`NeoRIFELanes = "main"`) Instead of All-NeoRIFE?
- **`1s` Main (`t = 0.5`):** `NeoRIFE_v1_5` excels at `t = 0.5`, producing crisp detail on `1s` motion.
- **`2s/3s` Static & Pans (`t ≠ 0.5`):** `RIFE 4.26` maintains cleaner linear `t`-spacing across `0.25/0.75` and `1/6..5/6` camera pans, avoiding subtle `2s/3s` pan unevenness seen when running `NeoRIFE_v1_5` on non-`0.5` timesteps.

---

## Key Integration Fixes (TensorRT + 6 GB VRAM)

1. **`force_fp16=False` on `vsmlrt.inference` for NeoRIFE**
   - `NeoRIFE_v1_5_fp16.onnx` contains internal `Range` (`IFillLayer`) and `Cast` (`CastLayer`) coordinate/indexing ops that must keep non-FP16 types (`int32`/`bool`/`fp32`).
   - Passing `force_fp16=True` adds `--layerOutputTypes=*:fp16 --precisionConstraints=obey`, causing `trtexec` to fail validation with a `0 MiB` engine.
   - Overriding `force_fp16=False` **only** on the NeoRIFE `vsmlrt.inference` calls (while keeping `fp16=True`, `RGBH`/`GRAYH` FP16 input, `output_format=1` FP16 output, and `force_fp16=True` on `RIFEMerge(426)`) builds cleanly in TensorRT 10.x.

2. **Bypassing NeoRIFE's Built-In `/Where` Gate (`NeoRIFE_v1_5_fp16_nogate.onnx`)**
   - Stock `NeoRIFE_v1_5_fp16.onnx` embeds a hardcoded diff/correlation detector (`/Resize` → `/Abs`/`/ReduceMean` + `/Sqrt`/`/Div` → `/Greater`/`/Less` → `/Where`) that discards the interpolated frame and outputs raw `img0` whenever frames fall outside its internal thresholds.
   - Pruning `/Where` and routing `/Slice_11_output_0` directly to `output` removes 58 dead gate nodes and leaves cadence/duplicate/scene-cut decisions strictly to the `.vpy` detector.

3. **Disabling Pinned CUDA Graphs on 6 GB VRAM (`MainCudaGraph = False`, `StaticCudaGraph = False`)**
   - Keeping both `1080p NeoRIFE` and `832p RIFE 4.26` CUDA Graphs pinned alongside `Anime4K 1440p` pushes Dedicated VRAM against Windows WDDM's 6 GB ceiling, causing random paging drop spikes.
   - Setting `MainCudaGraph = False` and `StaticCudaGraph = False` lets TensorRT share/reuse workspace memory cleanly and eliminates spike drops without lowering `WorkspaceMB` or resolution.

---

## Requirements

- **mpv** (`vo=gpu-next`, `gpu-api=d3d11`, `hwdec=qsv-copy`, `video-sync=audio`)
- **VapourSynth** (R73+ tested)
- **Plugins:**
  - `vs-mlrt` (`core.trt` / `vstrt.dll` + `trtexec`, TensorRT 10.15.1 tested)
  - `akarin` (`core.akarin.Expr`, `PropExpr`, `Select`)
  - `misc` (`core.misc.SCDetect`, optional — falls back to `akarin` cut guard if absent)
- **Python packages (only needed once to patch the ONNX):** `onnx`
- **Models:**
  - `rife_v4.26` (`ModelID = 426` for `vsmlrt.RIFEMerge`)
  - `NeoRIFE_v1_5_fp16.onnx` (patched via `patch_neorife_nogate.py` to `NeoRIFE_v1_5_fp16_nogate.onnx`)

---

## Setup

### 1. Strip the Built-In `/Where` Gate from `NeoRIFE_v1_5_fp16.onnx`

Run `patch_neorife_nogate.py` once from `cmd` / PowerShell (keeps your original `.onnx` untouched):

```bat
python.exe patch_neorife_nogate.py
