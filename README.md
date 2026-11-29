# NEORTX-1.5-Rife-4.26-hybrid
NeoRIFE 1.5 neural interpolation + RIFE 4.26-inspired custom made cadence orchestration + custom Tsuke-pan temporal scheduling.
NeoRIFE 1.5 + RIFE 4.26 Hybrid Cadence Interpolation

Real-time anime frame interpolation using VapourSynth, TensorRT and mpv.

This project combines NeoRIFE 1.5 neural interpolation with RIFE 4.26 cadence-aware interpolation, using a custom multi-lane architecture designed to improve motion smoothness while preserving the original timing and rhythm of anime animation.

Rather than applying one interpolation method to every scene, the pipeline uses different models and scheduling strategies depending on the type of motion being processed.

Highlights

NeoRIFE 1.5 handles the 1080p main lane, providing sharp midpoint interpolation for ordinary movement and fast action.

RIFE 4.26 handles the 832p static and camera-motion lane, supporting variable temporal positions through RIFEMerge.

Custom Tsuke-pan scheduling detects mixed camera-motion cadence and applies phase-aware interpolation.

Adaptive 2s/3s scheduling preserves animation cadence while managing GPU workload.

4s bridging and orbit-step cadence improve transitions across longer held sequences and camera movement.

TensorRT resource management keeps inference workloads within a configurable GPU budget.

The pipeline is tuned for 47.952 FPS output on a 75 W, 6 GB RTX 3060 Laptop GPU, with downstream Anime4K processing and mpv playback.

Architecture Overview

Lane / Stage

Resolution

Model / Backend

Purpose

1s Main Lane

1080p (1920×1088 inference canvas)

NeoRIFE 1.5 / TensorRT

Fast movement, action and midpoint interpolation (t = 0.5)

2s / 3s Static Lane

832p (1472×832 canvas)

RIFE 4.26 / RIFEMerge

Held frames, selective interpolation and arbitrary temporal positions

Tsuke-pan Scheduler

128×72 detection

VapourSynth / akarin

Camera-motion detection and phase-aligned temporal scheduling

Scene Detection

128×72

misc.SCDetect / akarin

Scene-cut protection and motion classification

Output Processing

Source resolution

VapourSynth

Resizing, chroma handling and controlled edge recovery

Why a Hybrid Architecture?

The two models are assigned different responsibilities based on their observed behavior in testing.

NeoRIFE 1.5 — Main Motion Lane

NeoRIFE 1.5 is used for midpoint interpolation (t = 0.5) in the 1080p main lane.

It handles ordinary movement and fast action while maintaining the higher-resolution inference path.

RIFE 4.26 — Static and Camera-Motion Lane

RIFE 4.26 handles the more specialized temporal scheduling requirements.

Its RIFEMerge implementation supports the different temporal positions required by the custom scheduler, including:

0.25 and 0.75

1/6 through 5/6

0.2 through 0.8

1/3 and 2/3

In testing, this arrangement provided more consistent temporal spacing during the custom 2s/3s and Tsuke-pan sequences than using NeoRIFE for every lane.

The result is a hybrid architecture that uses each model where it performs best in this particular pipeline.

Custom Cadence and Camera-Motion Scheduling

The interpolation scheduler is responsible for deciding when and how each lane should be used.

Tsuke-pan Interpolation

TsukePanCadence provides specialized detection for mixed-cadence camera movement.

It evaluates motion pulses across neighboring frames and identifies patterns that can benefit from phase-aligned interpolation.

Additional features include:

Temporal pulse detection.

Mixed 2-frame and 3-frame cadence recognition.

Phase-aligned interpolation scheduling.

Tsuke-specific frame selection.

Optional sawtooth whip-and-ease parallax behavior.

TsukeParallax enables the specialized camera-motion treatment rather than relying exclusively on linear scrolling.

Static Cadence Management

The static lane uses selectable profiles for 2s and 3s animation patterns.

The balanced profile combines full 2s processing with balanced 3s processing, allowing the scheduler to distinguish between ordinary held animation, camera movement and more demanding motion patterns.

GPU Budget Governors

Two independent governors manage the additional interpolation workload:

Budget3sGuard controls demanding 3s sequences.

Budget2sGuard optionally limits 2s interpolation, with Tsuke-specific scheduling.

PlainPan3Mode provides additional control over ordinary 3s camera pans.

These mechanisms allow the scheduler to adapt interpolation density without treating all animation sequences identically.

Scene-Cut and Orbit Protection

Structural scene detection and motion-inertia checks help prevent inappropriate interpolation across scene transitions.

Orbit-step cadence provides additional handling for large camera rotations and directional movement.

TensorRT Integration and Memory Optimization

The hybrid pipeline includes several model-specific TensorRT adjustments.

1. NeoRIFE FP16 Precision Handling

NeoRIFE uses vsmlrt.inference with force_fp16=False.

Although the ONNX model uses FP16 inference, certain internal operations require their original data types.

Forcing every layer output to FP16 can cause TensorRT engine-building failures involving indexing and conditional operations.

The integration therefore keeps:

FP16 inference enabled.

RGBH / GRAYH processing.

FP16 output.

force_fp16=False specifically for NeoRIFE inference.

RIFE 4.26 retains its separate TensorRT configuration.

2. Removing NeoRIFE's Built-in Motion Gate

The patched model, NeoRIFE_v1_5_fp16_nogate.onnx, removes NeoRIFE's internal /Where-based motion gate.

The original graph contains an embedded difference and correlation detector that can bypass interpolation and return the original input frame under certain conditions.

The patched graph routes the interpolated result directly to the output, removing 58 dead gate nodes.

This leaves cadence, duplicate-frame and scene-cut decisions to the external VapourSynth scheduler.

3. CUDA Graph Memory Management

Both inference lanes can operate with CUDA Graphs disabled:

MainCudaGraph = False

StaticCudaGraph = False

On the tested 6 GB GPU, keeping both lane graphs pinned alongside downstream Anime4K processing increased dedicated VRAM pressure.

Disabling these graphs reduced memory pressure and helped avoid the associated paging-related frame-drop spikes in the tested configuration.

The TensorRT workspace remains configurable without requiring a reduction in inference resolution.

Requirements

Core Software

VapourSynth R73 or newer.

mpv with gpu-next and D3D11 support.

TensorRT 10.x (10.15.1 tested).

vs-mlrt with TensorRT backend support.

VapourSynth Plugins

akarin — Expr, PropExpr and Select.

misc — SCDetect (optional; an alternative cut-detection path is available).

Models

RIFE 4.26 — Model ID 426 for vsmlrt.RIFEMerge.

NeoRIFE 1.5 FP16 ONNX — NeoRIFE_v1_5_fp16.onnx.

Patched NeoRIFE model — NeoRIFE_v1_5_fp16_nogate.onnx.

Python Dependencies

The onnx package is required for the one-time NeoRIFE ONNX patching process.

Setup

1. Patch the NeoRIFE ONNX Model

Run patch_neorife_nogate.py once using Command Prompt or PowerShell:

python.exe patch_neorife_nogate.py

The script generates NeoRIFE_v1_5_fp16_nogate.onnx while leaving the original ONNX model unchanged.

Use the patched model for the NeoRIFE inference lane.
