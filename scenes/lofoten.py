"""Wonder 4: Norway Lofoten Golden-Sunset Fjord (Reinefjord / Olstinden) — 4096^2 Snow-Streaked Coastal Granite + 3-Band GPU FFT Sea + 140k 3D Nordic Spruces & Skerries."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import moderngl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from engine import create_context, load_shader, clamp_tex, set_uniforms, OUT_DIR
from lens import CinemaLens, latin_hypercube_strata
from sea_fft import OceanFFT
from instancer import build_conifer_tree_mesh, build_sandstone_boulder_mesh, InstancedMeshPass


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def camera_basis(pos, target, roll_deg=0.0):
    fwd = normalize(np.asarray(target) - np.asarray(pos))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = normalize(np.cross(fwd, world_up))
    up = normalize(np.cross(right, fwd))
    if abs(roll_deg) > 1e-4:
        r = math.radians(roll_deg)
        c, s = math.cos(r), math.sin(r)
        right, up = right * c + up * s, -right * s + up * c
    return right, up, fwd


def lofoten_camera(t_norm):
    """Low sweeping cinematic drone glide skimming across rocky coastal skerries & FFT Arctic waves straight into Reinefjord toward the golden sunset!"""
    u = float(np.clip(t_norm, 0.0, 1.0))
    s = u * u * (3.0 - 2.0 * u)
    # Opens over the foreground fjord bay & wet rocky skerries looking straight down the molten sunset fjord mirror
    # flanked by soaring snow-streaked Olstinden (left) & Reinebringen (right), then glides smoothly forward over the glassy water!
    pos = np.array([
        -45.0 + 95.0 * s + 18.0 * math.sin(u * math.pi),
        125.0 - 52.0 * s + 8.0 * math.sin(u * math.pi),
        1080.0 - 460.0 * s,
    ])
    target = np.array([
        45.0 + 35.0 * s,
        135.0 - 18.0 * s,
        -420.0 - 120.0 * s,
    ])
    fov = 49.0 - 4.5 * s
    roll = -0.5 + 1.1 * s
    return pos, target, fov, roll


class LofotenScene:
    Z_NEAR = 1.0
    Z_FAR = 20000.0

    def __init__(self, ctx, grid_n=4096, world_size=3400.0):
        self.ctx = ctx
        self.grid_n = grid_n
        self.world_size = world_size
        # Low dramatic Arctic golden-hour sunset (6.8 deg elev) shining straight down the Reinefjord channel!
        self.sun_dir = normalize([0.245, 0.118, -0.962])

        t0 = time.perf_counter()
        self.rock_vol = self._bake_rock_volume(128)
        self.ocean = OceanFFT(ctx, n=256, wind_speed=16.5, wind_dir_deg=195.0)
        self.terrain_tex = self._bake_terrain()
        self.light_tex = self._bake_lighting()
        self.spruce_pass, self.boulder_pass = self._build_instanced_coast()

        qv = load_shader("quad.vert")
        self.scene_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("lofoten_scene.frag"))
        self.scene_vao = ctx.vertex_array(self.scene_prog, [])
        ctx.finish()
        print(
            f"[LOFOTEN FJORD] Baked 128^3 granite vol + 3-band GPU FFT sea + {grid_n}^2 peaks + lighting + "
            f"{self.spruce_pass.n_inst:,} 3D Nordic spruces + {self.boulder_pass.n_inst:,} coastal boulders in {(time.perf_counter()-t0)*1000:.1f} ms",
            flush=True,
        )

    def _bake_rock_volume(self, n=128):
        cs = self.ctx.compute_shader(load_shader("rock_volume.comp"))
        vol = self.ctx.texture3d((n, n, n), 4, dtype="f2")
        vol.repeat_x = True
        vol.repeat_y = True
        vol.repeat_z = True
        vol.filter = (moderngl.LINEAR, moderngl.LINEAR)
        vol.bind_to_image(0, read=False, write=True)
        cs.run(n // 8, n // 8, n // 8)
        self.ctx.memory_barrier()
        self.ctx.finish()
        cs.release()
        return vol

    def _bake_terrain(self):
        n = self.grid_n
        cs_gen = self.ctx.compute_shader(load_shader("lofoten_terrain.comp"))
        tex = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        set_uniforms(cs_gen, uWorldSize=float(self.world_size))
        tex.bind_to_image(0, read=False, write=True)
        cs_gen.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()
        cs_gen.release()
        return tex

    def _bake_lighting(self):
        n = self.grid_n
        cs_lit = self.ctx.compute_shader(load_shader("lofoten_light.comp"))
        light_tex = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        self.terrain_tex.use(0)
        light_tex.bind_to_image(0, read=False, write=True)
        set_uniforms(cs_lit, uWorldSize=float(self.world_size), uSunDir=tuple(self.sun_dir.tolist()))
        cs_lit.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()
        cs_lit.release()
        return light_tex

    def _build_instanced_coast(self):
        """Scatter hardy subarctic Nordic coastal spruces on low grassy fjord ledges/skerries (y=4..135m) & wet intertidal granite boulders!"""
        n = self.grid_n
        t_arr = np.frombuffer(self.terrain_tex.read(), dtype=np.float32).reshape((n, n, 4))
        l_arr = np.frombuffer(self.light_tex.read(), dtype=np.float32).reshape((n, n, 4)).copy()

        ds = 2
        ts = t_arr[::ds, ::ds]
        m = ts.shape[0]
        cell = self.world_size / n
        cell_ds = cell * ds
        h_ds = ts[..., 0]

        gy, gx = np.gradient(h_ds, cell_ds)
        slope_ds = np.hypot(gx, gy)

        coords = ((np.arange(m) + 0.5) / m - 0.5) * self.world_size
        XX, ZZ = np.meshgrid(coords, coords)
        lim = self.world_size * 0.410
        in_core = np.maximum(np.abs(XX), np.abs(ZZ)) < lim

        rng = np.random.default_rng(20261103)

        def sample_bilinear(xs, zs):
            u = np.clip((xs / self.world_size + 0.5) * n - 0.5, 2.0, n - 3.0)
            v = np.clip((zs / self.world_size + 0.5) * n - 0.5, 2.0, n - 3.0)
            x0 = np.floor(u).astype(np.int32)
            z0 = np.floor(v).astype(np.int32)
            fx = u - x0
            fz = v - z0
            h00 = t_arr[z0, x0, 0]
            h10 = t_arr[z0, x0 + 1, 0]
            h01 = t_arr[z0 + 1, x0, 0]
            h11 = t_arr[z0 + 1, x0 + 1, 0]
            hh = (h00 * (1 - fx) + h10 * fx) * (1 - fz) + (h01 * (1 - fx) + h11 * fx) * fz
            h_min = np.minimum(
                np.minimum(t_arr[z0 - 2, x0, 0], t_arr[z0 + 2, x0, 0]),
                np.minimum(t_arr[z0, x0 - 2, 0], t_arr[z0, x0 + 2, 0]),
            )
            dhx = (t_arr[z0, x0 + 2, 0] - t_arr[z0, x0 - 2, 0]) / (4.0 * cell)
            dhz = (t_arr[z0 + 2, x0, 0] - t_arr[z0 - 2, x0, 0]) / (4.0 * cell)
            slp = np.hypot(dhx, dhz)
            return hh, h_min, slp

        # 1. Subarctic coastal spruces & mountain pines clinging to sheltered low ledges & skerries (y = 4.5..135m)
        spruce_mask = in_core & (h_ds > 4.5) & (h_ds < 138.0) & (slope_ds < 0.72)
        sz, sx = np.nonzero(spruce_mask)
        n_sp = min(145000, len(sx))
        pick = rng.choice(len(sx), size=n_sp, replace=False) if n_sp > 0 else np.array([], dtype=np.int64)
        xs = ((sx[pick] + rng.random(n_sp)) / m - 0.5) * self.world_size
        zs = ((sz[pick] + rng.random(n_sp)) / m - 0.5) * self.world_size
        hh, hmin, slp = sample_bilinear(xs, zs)
        timber_p = np.clip((142.0 - hh) / 55.0, 0.0, 1.0)
        keep = (
            (np.maximum(np.abs(xs), np.abs(zs)) < lim)
            & (hh > 4.5)
            & (slp < 0.72)
            & ((hh - hmin) < 2.8)
            & (rng.random(len(xs)) < timber_p)
        )
        xs, zs, hh = xs[keep], zs[keep], hh[keep]
        s_sp = rng.uniform(1.6, 3.8, len(xs)) * np.clip((150.0 - hh) / 110.0, 0.55, 1.0)
        inst_spruce = np.stack([
            xs, hh - s_sp * 0.30, zs, s_sp,
            rng.uniform(0.0, 2.0 * math.pi, len(xs)),
            rng.uniform(-0.14, 0.14, len(xs)),
            rng.random(len(xs)),
            np.full(len(xs), 4.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        if len(xs) > 0:
            u_idx = np.clip(np.round((xs / self.world_size + 0.5) * n - 0.5).astype(np.int32), 2, n - 3)
            v_idx = np.clip(np.round((zs / self.world_size + 0.5) * n - 0.5).astype(np.int32), 2, n - 3)
            l_arr[v_idx, u_idx, 1] *= 0.68
            l_arr[v_idx, u_idx, 0] *= 0.76
            self.light_tex.write(np.ascontiguousarray(l_arr, dtype=np.float32).tobytes())

        # 2. Wet dark coastal gabbro boulders lining every skerry & rocky fjord intertidal shoreline (y = 0.2..24m, subtype 6!)
        bould_mask = in_core & (h_ds > 0.2) & (h_ds < 24.0) & (slope_ds < 0.85)
        bz, bx = np.nonzero(bould_mask)
        n_b = min(24000, len(bx))
        pb = rng.choice(len(bx), size=n_b, replace=False) if n_b > 0 else np.array([], dtype=np.int64)
        bxs = ((bx[pb] + rng.random(n_b)) / m - 0.5) * self.world_size
        bzs = ((bz[pb] + rng.random(n_b)) / m - 0.5) * self.world_size
        bhh, bhmin, bslp = sample_bilinear(bxs, bzs)
        bkeep = (np.maximum(np.abs(bxs), np.abs(bzs)) < lim) & (bhh > 0.2) & (bslp < 0.85) & ((bhh - bhmin) < 2.6)
        bxs, bzs, bhh = bxs[bkeep], bzs[bkeep], bhh[bkeep]
        bs = rng.uniform(0.55, 1.85, len(bxs))
        inst_bould = np.stack([
            bxs, bhh - bs * 0.34, bzs, bs,
            rng.uniform(0.0, 2.0 * math.pi, len(bxs)),
            rng.uniform(-0.35, 0.35, len(bxs)),
            rng.random(len(bxs)),
            np.full(len(bxs), 6.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        spruce_pass = InstancedMeshPass(self.ctx, build_conifer_tree_mesh(seed=601), inst_spruce)
        boulder_pass = InstancedMeshPass(self.ctx, build_sandstone_boulder_mesh(seed=602), inst_bould)
        return spruce_pass, boulder_pass

    def render_frame(self, lens, t_sec, dur_sec=9.0, samples=16, shutter=0.40, frame_idx=0):
        strata = latin_hypercube_strata(samples)
        inv_n = 1.0 / len(strata)
        dt_frame = 1.0 / 60.0
        aspect = lens.width / float(lens.height)

        # Advance 3-band GPU FFT North Atlantic swells to exact shutter midpoint for clean crisp waves!
        self.ocean.step(t_sec + 18.0)

        lens.begin_frame()
        for s_idx, (su, sx, sy) in enumerate(strata):
            ts = t_sec + su * shutter * dt_frame
            pos, target, fov, roll = lofoten_camera(ts / dur_sec)
            right, up, fwd = camera_basis(pos, target, roll)
            tan_half = math.tan(math.radians(fov * 0.5))

            common_cam = dict(
                uCamPos=tuple(pos.tolist()),
                uCamRight=tuple(right.tolist()),
                uCamUp=tuple(up.tolist()),
                uCamFwd=tuple(fwd.tolist()),
                uTanHalfFov=float(tan_half),
                uAspect=float(aspect),
                uSubpixel=(float(sx), float(sy)),
                uRes=(float(lens.width), float(lens.height)),
                uZNear=float(self.Z_NEAR),
                uZFar=float(self.Z_FAR),
                uWorldSize=float(self.world_size),
                uSunDir=tuple(self.sun_dir.tolist()),
            )

            # Pass 1: Raymarch 4096^2 snow-streaked Lofoten granite peaks + 3-band GPU FFT ocean + glassy fjord reflections!
            lens.sub_fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.depth_func = "1"
            self.terrain_tex.use(0)
            self.light_tex.use(1)
            self.ocean.out_texs[0].use(2)
            self.ocean.out_texs[1].use(3)
            self.ocean.out_texs[2].use(4)
            self.rock_vol.use(5)
            set_uniforms(
                self.scene_prog,
                uTerrain=0, uLight=1, uSea0=2, uSea1=3, uSea2=4, uRockVol=5,
                uTime=float(ts), uSampleIdx=int(frame_idx * 32 + s_idx),
                **common_cam,
            )
            self.scene_vao.render(moderngl.TRIANGLES, vertices=3)

            # Pass 2: Hardware-rasterize 140k+ 3D Nordic coastal spruces & wet dark gabbro shoreline boulders!
            eco_u = dict(
                uSunCol=(5.20, 2.35, 0.92),
                uSkyCol=(0.22, 0.34, 0.68),
                uBounceCol=(0.55, 0.32, 0.24),
                uFogCool=(0.26, 0.34, 0.56),
                uFogWarm=(2.05, 0.92, 0.45),
                uFogDensity=0.000088,
                **common_cam,
            )
            self.spruce_pass.render(self.light_tex, **eco_u)
            self.boulder_pass.render(self.light_tex, **eco_u)

            lens.accumulate_subframe(inv_n)

        lens.finish_frame(
            exposure=0.76,
            bloom_strength=0.068,
            frame_index=frame_idx,
            vignette=0.36,
            grade_shadow=(0.002, 0.006, 0.022),
            grade_high=(0.018, 0.004, -0.010),
            sat=1.14,
            grain=0.0035,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--outdir", default=str(OUT_DIR / "lofoten_proof"))
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = create_context(require=450)
    scene = LofotenScene(ctx, grid_n=4096, world_size=3400.0)
    lens = CinemaLens(ctx, args.width, args.height)

    beats = [
        ("01_reinefjord_sunset_wide_t0.5s", 0.5),
        ("02_olstinden_mirror_bay_t4.5s", 4.5),
        ("03_skerry_waves_golden_t8.2s", 8.2),
    ]
    report = {}
    saved_paths = []
    for idx, (name, ts) in enumerate(beats):
        t0 = time.perf_counter()
        scene.render_frame(lens, ts, dur_sec=9.0, samples=args.samples, frame_idx=idx * 60)
        ctx.finish()
        out_jpg = out_dir / f"{name}.jpg"
        stats = lens.save_image(out_jpg, quality=95)
        dt = time.perf_counter() - t0
        stats["renderSec"] = round(dt, 2)
        report[name] = stats
        saved_paths.append((name, out_jpg, stats))
        print(f"[STILL] {name} ({args.width}x{args.height} @ {args.samples}spp) in {dt:.2f}s | {stats}", flush=True)

    im_mid = Image.open(saved_paths[1][1])
    w, h = im_mid.size
    crop_peak = im_mid.crop((w // 2 - 580, h // 2 - 220, w // 2 + 380, h // 2 + 320))
    sheet = Image.new("RGB", (1920, 1140), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    panels = [
        (Image.open(saved_paths[0][1]).resize((940, 529), Image.LANCZOS), (10, 36), f"01 Lofoten Reinefjord Sunset (t=0.5s) | L={saved_paths[0][2]['L']} clip={saved_paths[0][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[1][1]).resize((940, 529), Image.LANCZOS), (970, 36), f"02 Olstinden Mirror Bay & FFT Sea (t=4.5s) | L={saved_paths[1][2]['L']} clip={saved_paths[1][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[2][1]).resize((940, 529), Image.LANCZOS), (10, 595), f"03 Coastal Skerries & Golden Swells (t=8.2s) | L={saved_paths[2][2]['L']} clip={saved_paths[2][2]['whiteClipPct']}%"),
        (crop_peak.resize((940, 529), Image.LANCZOS), (970, 595), "04 Native 4K 1:1 Crop (Snow-Streaked Granite + FFT Sea + Sunset Reflections)"),
    ]
    for im, pos, lbl in panels:
        sheet.paste(im, pos)
        draw.text((pos[0] + 8, pos[1] - 24), lbl, fill=(245, 220, 160))
    sheet_path = out_dir / "lofoten_4k_proof_sheet_v2.jpg"
    sheet.save(sheet_path, quality=94, subsampling=0)
    (out_dir / "telemetry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 4K proof sheet -> {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
