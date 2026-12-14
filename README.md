# TERRA

**Four global natural wonders rendered 100% from code — zero 3D models, zero texture packs, zero AI video.**

Built with Python, ModernGL, and OpenGL 4.5 Compute Shaders, inspired by [Leonxlnx/watershed](https://github.com/Leonxlnx/watershed). Every mountain ridge, quartz-sandstone spire, conifer needle, boulder, cloud billow, and North Atlantic swell is synthesized mathematically on the GPU and filmed through a linear-light HDR Latin-Hypercube camera pipeline at native **4K60 (3840x2160 @ 60fps)**.

![TERRA Four Global Natural Wonders](docs/00-global-showcase.jpg)

---

## The Four Wonders

### 1. Grand Canyon / Horseshoe Bend Sunrise (USA)
`4096x4096` Navajo Sandstone stratigraphy + 24-pass steep-preserving talus rill erosion + 2-pass multi-bounce terracotta canyon radiosity + un-double-fogged raytraced emerald Colorado River reflections + **28,927** GPU-instanced 3D desert sagebrush, riverbank tamarisk, and sandstone boulders.

![Grand Canyon Sunrise](docs/01-grand-canyon.jpg)

### 2. Zhangjiajie Wulingyuan Cloud Sea (China)
`4096x4096` Devonian orthogonal joint-fracture quartz-sandstone spires + `128^3` seamless 3D rock cleavage volume + **330,000+** finely scaled GPU-instanced 3D mountain conifers and subtropical canopy crowns + depth-aware altitude-shadowed sunrise sea of clouds.

![Zhangjiajie Cloud Sea](docs/02-zhangjiajie.jpg)

### 3. Southern Alps Glacial Basin (New Zealand)
`4096x4096` 18-pass glacially and hydraulically eroded granite massif with micro-crevice snow accumulation + **367,125** GPU-instanced 3D alpine spruce conifers + **15,177** glacial granite boulders + crystal-turquoise glacial-flour tarn and winding snowmelt creek with raytraced peak reflections.

![Southern Alps Glacial Basin](docs/03-southern-alps.jpg)

### 4. Lofoten Reinefjord Golden Sunset (Norway)
`4096x4096` coastal Arctic granite horns and wet intertidal skerries + **3-band GPU 2D-IFFT** Phillips/JONSWAP North Atlantic swells (`swell_rms=1.14m`, `chop_rms=0.29m`, `cap_rms=0.07m`) damping smoothly into a glassy sheltered mirror bay + **127,382** 3D Nordic coastal spruces + **23,513** dark coastal gabbro boulders + backlit twilight-gold stratocumulus sky.

![Lofoten Sunset Fjord](docs/04-lofoten-fjord.jpg)

---

## Architecture

TERRA uses a **hybrid 3-pass linear HDR pipeline** (`src/engine.py`, `src/lens.py`, `src/instancer.py`, `src/sea_fft.py`):

1. **GPU Compute World Bake (`4096x4096` RGBA32F + `128^3` RGBA16F)**:
   - Synthesizes procedural terrain, hydraulic/thermal erosion, long-range directional shadows, 16-direction horizon sky ambient occlusion, multi-bounce canyon radiosity, and seamless 3D fractured rock cleavage/cavity volumes (`src/glsl/rock_volume.comp`).
2. **Hybrid Pass 1 + Pass 2 + Pass 3 per Latin-Hypercube Subframe**:
   - **Pass 1 (Raymarched Terrain & Water)**: Lipschitz-bounded terrain & displaced 3-band FFT ocean raymarcher writing exact hardware `gl_FragDepth`.
   - **Pass 2 (Hardware-Instanced 3D Ecosystems)**: Renders up to 380,000 procedural 3D meshes (`build_conifer_tree_mesh`, `build_desert_shrub_mesh`, `build_sandstone_boulder_mesh`) sharing identical subpixel jitter, lighting maps, and atmospheric fog against the exact Pass 1 depth buffer.
   - **Pass 3 (Depth-Aware Volumetric Clouds)**: Samples the hardware depth texture without feedback loops to composite sculpted billowing clouds around spires and peaks.
3. **Cinema Optical Post-Processing (`src/lens.py`)**:
   - Stratified 3D `(shutter_t, subpixel_x, subpixel_y)` Latin-Hypercube accumulation in `RGBA32F` linear light, 7-level optical bloom pyramid, ACES filmic tone curve, and subtle 35mm sensor grain.
   - Zero-copy framebuffer streaming straight from OpenGL into `ffmpeg` (`render_wonder.py`) for lossless-to-encoder 4K60 mastering.

---

## Quick Start

Requires an OpenGL 4.5 capable GPU (NVIDIA EGL headless or desktop GL), Python 3.10+, and `ffmpeg`.

```bash
pip install -r requirements.txt

# Render a 4K proof sheet for any wonder
python3 scenes/canyon.py --width 3840 --height 2160 --samples 16
python3 scenes/zhangjiajie.py --width 3840 --height 2160 --samples 16
python3 scenes/alpine_fjord.py --width 3840 --height 2160 --samples 16
python3 scenes/lofoten.py --width 3840 --height 2160 --samples 16

# Render 9-second native 4K60 master segments directly into FFmpeg
python3 render_wonder.py --wonder canyon      --samples 10 --out out/film/w1_canyon_4k60.mp4
python3 render_wonder.py --wonder zhangjiajie --samples 12 --out out/film/w2_zhangjiajie_4k60.mp4
python3 render_wonder.py --wonder alpine      --samples 10 --out out/film/w3_alpine_4k60.mp4
python3 render_wonder.py --wonder lofoten     --samples 10 --out out/film/w4_lofoten_4k60.mp4

# Assemble final 36s 4K60 + 1080p60 beat-synced master film
python3 assemble_film.py
```

---

## Benchmarks (NVIDIA L4, 24GB VRAM, Headless EGL)

| Wonder | Resolution | Samples | 3D Instances | Render Time / Frame |
|---|---|---|---|---|
| 1. Grand Canyon Sunrise | 3840x2160 | 10-16 spp | 28,927 | 0.35 - 0.65 s |
| 2. Zhangjiajie Cloud Sea | 3840x2160 | 12-16 spp | 330,000+ | 1.15 - 1.70 s |
| 3. Southern Alps Basin | 3840x2160 | 10-16 spp | 382,302 | 0.80 - 1.35 s |
| 4. Lofoten Sunset Fjord | 3840x2160 | 10-16 spp | 150,895 | 0.55 - 0.90 s |

---

## Audio & Credits

- **Soundtrack**: Bedřich Smetana, *Má vlast: Vltava (The Moldau)*, performed by the **Musopen Symphony Orchestra** (Creative Commons **CC0 1.0 Public Domain** via Wikimedia Commons).
- **Inspiration**: [Leonxlnx/watershed](https://github.com/Leonxlnx/watershed) for demonstrating how far pure procedural GLSL + GPU-instanced ecosystems can go without external assets.
- **License**: MIT License.
