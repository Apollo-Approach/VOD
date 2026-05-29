# Vectors On Demand (VOD) Distributed Architecture

VOD is a professional-grade, multi-engine vectorization platform designed as an Inkscape Extension. It seamlessly processes raster images (like dense sketches, photographs, or AI generations) and mathematically converts them into crisp, infinite-resolution SVG vectors. 

Crucially, VOD operates as a **Distributed Hybrid Architecture**, harnessing lightweight local processing (FastAPI/Rust) combined with heavy GPU neural networks (PyTorch/Remote GPU) to handle incredibly complex workloads without locking up or crashing the user's desktop.

## 🏆 Project Retrospective & Primary Use-Case

> **Note on SVG Conversion vs. Character Separation**
> After extensive testing across multiple mathematical tracing engines (AutoTrace, VTracer, Deep Sketch, etc.), we concluded that this plugin **works perfectly as a Character Separator and Extractor in Inkscape**. The AI background removal (BiRefNet) combined with the AI upscalers flawlessly lifts complex characters and objects out of their backgrounds.
> 
> However, for the final step of generating the multi-color vector paths themselves, **Inkscape's native `Trace Bitmap` tools ultimately proved more effective and mathematically precise for overall image conversion to SVG.** 
> 
> Use this plugin to seamlessly separate, upscale, and prepare your characters using remote AI GPUs, and then pass them off to Inkscape's native vectorizer for the final cut!

## The Four Tracing Engines

VOD now features four distinct algorithmic engines, each specialized for a specific type of artwork:

### 1. Standard Shapes (VTracer Engine)
* **Under the Hood:** Written in blazingly fast Rust.
* **Best For:** Photographs, solid logos, flat-color artwork, and anime-style images.
* **Behavior:** Processes full-color images by dynamically clustering millions of pixels into a precise `K`-color palette using OpenCV K-Means. It forces a `hierarchical='cutout'` mode to generate distinct, non-overlapping SVG puzzle pieces, guaranteeing zero black box background distortions.

### 2. Single Line Centerline (AutoTrace Engine)
* **Under the Hood:** Classic AutoTrace algorithm ported to the API.
* **Best For:** Smooth, flowing single-weight strokes, lettering, and typography.
* **Behavior:** Instead of drawing an outline *around* a stroke (creating a filled polygon), it mathematically calculates the centerline of the stroke and returns a single Bézier curve with a designated stroke width.

### 3. Fast Sketch Lines (LingDong Skeleton)
* **Under the Hood:** Topological skeletonization (`Skeletrace` / `Skelite`).
* **Best For:** Highly intricate sketches with jagged, hand-drawn strokes.
* **Behavior:** Rapidly reduces thick pixels down to a 1-pixel-wide topological skeleton. Instead of Bézier curves, it generates highly optimized jagged polylines that preserve the rigid, hand-drawn feel of a pencil or pen. 

### 4. AI Sketch & Hatching (Deep Sketch Engine)
* **Under the Hood:** A massive PyTorch implicit surface field neural network running on the Remote GPU Node.
* **Best For:** Incredibly dense, cross-hatched, overlapping ink drawings that crash traditional vectorizers.
* **Behavior:** Bypasses simple edge detection entirely. Uses dual contouring and implicit mathematics to infer strokes even when lines physically merge or overlap. **Note:** Due to the extreme mathematical complexity, this engine can take up to 10 minutes for full-page dense hatching.

---

## Line-Art Pre-Processing (Optional)

Before single-color line art is traced, VOD can optionally run AI pre-processors:
- **Light Edge Cleaning (TEED):** A lightweight convolutional network that cleans up fuzzy or blurry edges.
- **Aggressive Line Thinning (SketchKeras):** A neural network that aggressively thins down thick, blobby lines before vectorization.
- **AI Image Upscaling (RealESRGAN):** Upsamples low-resolution sketches to repair pixel gaps and broken lines.

---

## System Architecture

VOD operates across a triad of systems. The Inkscape UI sends HTTP payloads to the API Orchestrator. The Orchestrator routes lightweight algorithms locally, but delegates massive PyTorch workloads to the external Remote GPU node via a strictly controlled SSH pipe.

```mermaid
sequenceDiagram
    participant S as local workstation (Inkscape UI)
    participant L as API Server (API Orchestrator)
    participant G as Remote GPU Node (PyTorch GPU)

    S->>L: POST /vectorize (Image + Sliders)
    Note over S: 10-Minute HTTP Timeout

    alt tracing_mode == "deep_sketch"
        L->>G: SSH Pipe to Remote GPU Node
        Note over G: Locks GPU & Kills Llama.cpp
        Note over G: predict_s1.py (Neural Implicit Fields)
        G-->>L: Returns highly-dense SVG
        L-->>S: Returns SVG Vector Paths
    else tracing_mode == "trace_skeleton" or "autotrace"
        Note over L: Local Topological Extraction
        L-->>S: Returns Single-Line SVG Paths
    else tracing_mode == "vtracer" (Color Posterization)
        Note over L: Pure K-Means on Pristine RGB
        Note over L: VTracer ('cutout' mode)
        L-->>S: Returns Layered SVG Polygons
    else Segmentation (Background Removal)
        L->>G: SSH Pipe to Remote GPU Node
        Note over G: BiRefNet strips background
        G-->>L: Returns Transparent PNG
        L-->>S: Returns Transparent PNG
    end
    
    Note over S: Inkscape seamlessly drops result on canvas
```

## Fail-Safes & GPU Locking

To prevent hardware crashes, the GPU node implements a strict `gpu_handoff.sh` protocol. Since PyTorch workloads (like Deep Sketch) require large continuous blocks of VRAM, the orchestrator automatically:
1. Shuts down resting LLM endpoints (`llama.service`, `llama-kash.service`).
2. Polls `/dev/nvidia0` and waits up to 5 minutes for the VRAM to clear.
3. Issues a `SIGKILL` to stubborn processes.
4. Executes the AI vectorization with `PYTORCH_ALLOC_CONF="expandable_segments:True"`.
5. Uses a `trap` to automatically restart the LLM services regardless of success or failure.

## Installation & Deployment
- **Inkscape Client:** Copy `vod_extension.inx` and `vod_extension.py` to `%APPDATA%\inkscape\extensions`.
- **API Orchestrator:** Run `docker-compose up --build -d` on the API Server node.
- **GPU Node:** Ensure `gpu_handoff.sh` is deployed to the Remote GPU node with Linux line endings (`dos2unix`).

## Credits & Acknowledgements
A massive thank you to **Corridor Digital** for creating the original CorridorKey, which served as the foundation for the `EZ-CorridorKey` fork utilized in this project. Their groundbreaking work in making advanced AI matting, background removal, and vectorization techniques accessible has been instrumental in the development of the VOD architecture.
