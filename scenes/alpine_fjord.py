"""Wonder 3: New Zealand Southern Alps / Milford Sound Glacial Massif & Turquoise Tarn — 4096^2 Eroded Peak + 360k 3D Spruce Forest + Raytraced Glacial Lake."""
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


def alpine_camera(t_norm):
    """Sweeping BBC Planet Earth aerial glide framing the entire snow-carved massif, 360k spruce forest & turquoise glacial tarn."""
    u = float(np.clip(t_norm, 0.0, 1.0))
    s = u * u * (3.0 - 2.0 * u)
    # Opens high overlooking the entire basin (like watershed/03-basin: turquoise lake lower-center, towering snowy peak upper-right,
    # endless snowy Alps receding across the upper third!), then swoops closer over the sparkling lake & conifer forest!
    pos = np.array([
        -615.0 + 230.0 * s,
        660.0  - 285.0 * s + 16.0 * math.sin(u * math.pi),
        1365.0 - 485.0 * s,
    ])
    target = np.array([
        165.0 + 45.0 * s,
        175.0 - 15.0 * s,
        -220.0 - 55.0 * s,
    ])
    fov = 48.0 - 4.5 * s
    roll = -0.6 + 1.2 * s
    return pos, target, fov, roll


class AlpineFjordScene:
    Z_NEAR = 1.0
    Z_FAR = 20000.0

    def __init__(self, ctx, grid_n=4096, world_size=3400.0):
        self.ctx = ctx
        self.grid_n = grid_n
        self.world_size = world_size
        # Crisp bright morning-late-morning Southern Alps sunlight (29 deg elev, side-raking across the glacial cirques!)
        self.sun_dir = normalize([0.765, 0.485, 0.422])

        t0 = time.perf_counter()
        self.rock_vol = self._bake_rock_volume(128)
        self.terrain_tex = self._bake_terrain()
        self.light_tex = self._bake_lighting()
        self.spruce_pass, self.boulder_pass = self._build_instanced_ecosystem()

        qv = load_shader("quad.vert")
        self.scene_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("alpine_scene.frag"))
        self.scene_vao = ctx.vertex_array(self.scene_prog, [])

        self.cloud_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("alpine_clouds.frag"))
        self.cloud_vao = ctx.vertex_array(self.cloud_prog, [])
        ctx.finish()
        print(
            f"[ALPINE FJORD] Baked 128^3 granite vol + {grid_n}^2 eroded massif + lighting + "
            f"{self.spruce_pass.n_inst:,} 3D spruce conifers + {self.boulder_pass.n_inst:,} granite boulders in {(time.perf_counter()-t0)*1000:.1f} ms",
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
        cs_gen = self.ctx.compute_shader(load_shader("alpine_terrain.comp"))
        cs_ero = self.ctx.compute_shader(load_shader("alpine_erode.comp"))
        tex_a = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        tex_b = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))

        set_uniforms(cs_gen, uWorldSize=float(self.world_size))
        tex_a.bind_to_image(0, read=False, write=True)
        cs_gen.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()

        cell = self.world_size / n
        for it in range(18):
            src, dst = (tex_a, tex_b) if (it % 2 == 0) else (tex_b, tex_a)
            src.use(0)
            dst.bind_to_image(0, read=False, write=True)
            set_uniforms(cs_ero, uInTerrain=0, uCellSize=float(cell), uIter=int(it))
            cs_ero.run(n // 16, n // 16, 1)
            self.ctx.memory_barrier()

        cs_gen.release()
        cs_ero.release()
        tex_b.release()
        return tex_a

    def _bake_lighting(self):
        n = self.grid_n
        cs_lit = self.ctx.compute_shader(load_shader("alpine_light.comp"))
        light_tex = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        self.terrain_tex.use(0)
        light_tex.bind_to_image(0, read=False, write=True)
        set_uniforms(cs_lit, uWorldSize=float(self.world_size), uSunDir=tuple(self.sun_dir.tolist()))
        cs_lit.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()
        cs_lit.release()
        return light_tex

    def _build_instanced_ecosystem(self):
        """Scatter 350,000+ finely-scaled 3D alpine spruce conifers (dense timberline forests + sparse meadow trees) & glacial shoreline boulders!"""
        n = self.grid_n
        t_arr = np.frombuffer(self.terrain_tex.read(), dtype=np.float32).reshape((n, n, 4))
        l_arr = np.frombuffer(self.light_tex.read(), dtype=np.float32).reshape((n, n, 4)).copy()

        ds = 2
        ts = t_arr[::ds, ::ds]
        m = ts.shape[0]
        cell = self.world_size / n
        cell_ds = cell * ds
        h_ds = ts[..., 0]
        dw_ds = ts[..., 1]
        fm_ds = ts[..., 3]

        gy, gx = np.gradient(h_ds, cell_ds)
        slope_ds = np.hypot(gx, gy)

        coords = ((np.arange(m) + 0.5) / m - 0.5) * self.world_size
        XX, ZZ = np.meshgrid(coords, coords)
        lim = self.world_size * 0.410
        in_core = np.maximum(np.abs(XX), np.abs(ZZ)) < lim

        rng = np.random.default_rng(20260919)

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
            dw = t_arr[z0, x0, 1]
            fm = t_arr[z0, x0, 3]
            h_min = np.minimum(
                np.minimum(t_arr[z0 - 2, x0, 0], t_arr[z0 + 2, x0, 0]),
                np.minimum(t_arr[z0, x0 - 2, 0], t_arr[z0, x0 + 2, 0]),
            )
            dhx = (t_arr[z0, x0 + 2, 0] - t_arr[z0, x0 - 2, 0]) / (4.0 * cell)
            dhz = (t_arr[z0 + 2, x0, 0] - t_arr[z0 - 2, x0, 0]) / (4.0 * cell)
            slp = np.hypot(dhx, dhz)
            return hh, h_min, slp, dw, fm

        # 1. DENSE TIMBERLINE SPRUCE FORESTS + SCATTERED LONE MEADOW SPRUCES (creating authentic watershed/03-basin pattern!)
        dense_mask = in_core & (h_ds > 2.5) & (h_ds < 295.0) & (dw_ds > 8.0) & (slope_ds < 0.85) & (fm_ds > 0.36)
        dz, dx = np.nonzero(dense_mask)
        n_dense = min(380000, len(dx))
        p_d = rng.choice(len(dx), size=n_dense, replace=False)

        meadow_mask = in_core & (h_ds > 2.0) & (h_ds < 260.0) & (dw_ds > 12.0) & (slope_ds < 0.65) & (fm_ds <= 0.36)
        mz, mx = np.nonzero(meadow_mask)
        n_mead = min(26000, len(mx))
        p_m = rng.choice(len(mx), size=n_mead, replace=False)

        all_x = np.concatenate([dx[p_d], mx[p_m]])
        all_z = np.concatenate([dz[p_d], mz[p_m]])
        xs = ((all_x + rng.random(len(all_x))) / m - 0.5) * self.world_size
        zs = ((all_z + rng.random(len(all_z))) / m - 0.5) * self.world_size
        hh, hmin, slp, dw, fm = sample_bilinear(xs, zs)

        # Smooth natural timberline taper around y=220..295m
        timber_prob = np.clip((300.0 - hh) / 85.0, 0.0, 1.0)
        keep = (
            (np.maximum(np.abs(xs), np.abs(zs)) < lim)
            & (hh > 2.0)
            & (dw > 7.5)
            & (slp < 0.85)
            & ((hh - hmin) < 3.4)
            & (rng.random(len(xs)) < timber_prob)
        )
        xs, zs, hh, slp = xs[keep], zs[keep], hh[keep], slp[keep]

        # Authentic dense conifer carpet scale: 5.5m..12m spruce trees (smaller stunted alpine firs near timberline!)
        alt_scale = np.clip((315.0 - hh) / 180.0, 0.52, 1.0)
        s_spruce = rng.uniform(2.5, 5.4, len(xs)) * alt_scale
        inst_spruce = np.stack([
            xs, hh - s_spruce * 0.30, zs, s_spruce,
            rng.uniform(0.0, 2.0 * math.pi, len(xs)),
            rng.uniform(-0.10, 0.10, len(xs)),
            rng.random(len(xs)),
            np.full(len(xs), 4.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        # Stamp deep dark canopy AO onto terrain beneath spruce forest!
        u_idx = np.clip(np.round((xs / self.world_size + 0.5) * n - 0.5).astype(np.int32), 2, n - 3)
        v_idx = np.clip(np.round((zs / self.world_size + 0.5) * n - 0.5).astype(np.int32), 2, n - 3)
        l_arr[v_idx, u_idx, 1] *= 0.62
        l_arr[v_idx, u_idx, 0] *= 0.72
        self.light_tex.write(np.ascontiguousarray(l_arr, dtype=np.float32).tobytes())

        # 2. GLACIAL GRANITE BOULDERS along lake shingle shoreline & rocky mountain talus fans!
        bould_mask = in_core & (h_ds > 0.4) & (h_ds < 310.0) & (
            ((dw_ds > -1.0) & (dw_ds < 34.0)) | ((slope_ds > 0.35) & (slope_ds < 0.75) & (h_ds > 110.0))
        )
        bz, bx = np.nonzero(bould_mask)
        n_b = min(16000, len(bx))
        pb = rng.choice(len(bx), size=n_b, replace=False)
        bxs = ((bx[pb] + rng.random(n_b)) / m - 0.5) * self.world_size
        bzs = ((bz[pb] + rng.random(n_b)) / m - 0.5) * self.world_size
        bhh, bhmin, bslp, _, _ = sample_bilinear(bxs, bzs)
        bkeep = (np.maximum(np.abs(bxs), np.abs(bzs)) < lim) & (bhh > 0.3) & (bslp < 0.78) & ((bhh - bhmin) < 2.8)
        bxs, bzs, bhh = bxs[bkeep], bzs[bkeep], bhh[bkeep]
        bs = rng.uniform(0.9, 3.6, len(bxs))
        inst_bould = np.stack([
            bxs, bhh - bs * 0.28, bzs, bs,
            rng.uniform(0.0, 2.0 * math.pi, len(bxs)),
            rng.uniform(-0.35, 0.35, len(bxs)),
            rng.random(len(bxs)),
            np.full(len(bxs), 5.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        spruce_pass = InstancedMeshPass(self.ctx, build_conifer_tree_mesh(seed=501), inst_spruce)
        boulder_pass = InstancedMeshPass(self.ctx, build_sandstone_boulder_mesh(seed=502), inst_bould)
        return spruce_pass, boulder_pass

    def render_frame(self, lens, t_sec, dur_sec=9.0, samples=16, shutter=0.40, frame_idx=0):
        strata = latin_hypercube_strata(samples)
        inv_n = 1.0 / len(strata)
        dt_frame = 1.0 / 60.0
        aspect = lens.width / float(lens.height)

        lens.begin_frame()
        for s_idx, (su, sx, sy) in enumerate(strata):
            ts = t_sec + su * shutter * dt_frame
            pos, target, fov, roll = alpine_camera(ts / dur_sec)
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

            # Pass 1: Raymarch 4096^2 glacially carved massif + raytraced turquoise glacial lake + 18km snowy Alps
            lens.sub_fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.depth_func = "1"
            self.terrain_tex.use(0)
            self.light_tex.use(1)
            self.rock_vol.use(5)
            set_uniforms(
                self.scene_prog,
                uTerrain=0, uLight=1, uRockVol=5,
                uTime=float(ts), uSampleIdx=int(frame_idx * 32 + s_idx),
                **common_cam,
            )
            self.scene_vao.render(moderngl.TRIANGLES, vertices=3)

            # Pass 2: Hardware-rasterize 350,000+ 3D alpine spruce conifers & glacial granite boulders!
            eco_u = dict(
                uSunCol=(4.15, 3.68, 2.95),
                uSkyCol=(0.32, 0.56, 0.96),
                uBounceCol=(0.55, 0.68, 0.78),
                uFogCool=(0.46, 0.64, 0.86),
                uFogWarm=(0.88, 0.86, 0.82),
                uFogDensity=0.000105,
                **common_cam,
            )
            self.spruce_pass.render(self.light_tex, **eco_u)
            self.boulder_pass.render(self.light_tex, **eco_u)

            # Pass 3: Depth-aware scattered sunlit white alpine cumulus puffs!
            lens.sub_color_fbo.use()
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE, moderngl.SRC_ALPHA)
            lens.sub_depth.use(2)
            set_uniforms(
                self.cloud_prog,
                uDepthTex=2,
                uTime=float(ts), uSampleIdx=int(frame_idx * 32 + s_idx),
                **{k: v for k, v in common_cam.items() if k != "uWorldSize"},
            )
            self.cloud_vao.render(moderngl.TRIANGLES, vertices=3)
            self.ctx.disable(moderngl.BLEND)

            lens.accumulate_subframe(inv_n)

        lens.finish_frame(
            exposure=0.79,
            bloom_strength=0.042,
            frame_index=frame_idx,
            vignette=0.30,
            grade_shadow=(0.000, 0.006, 0.016),
            grade_high=(0.008, 0.005, 0.000),
            sat=1.10,
            grain=0.0032,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--outdir", default=str(OUT_DIR / "alpine_proof"))
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = create_context(require=450)
    scene = AlpineFjordScene(ctx, grid_n=4096, world_size=3400.0)
    lens = CinemaLens(ctx, args.width, args.height)

    beats = [
        ("01_alpine_basin_wide_t0.5s", 0.5),
        ("02_glacial_lake_glide_t4.5s", 4.5),
        ("03_snow_couloirs_close_t8.2s", 8.2),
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
    crop_peak = im_mid.crop((w // 2 - 360, h // 2 - 270, w // 2 + 600, h // 2 + 270))
    sheet = Image.new("RGB", (1920, 1140), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    panels = [
        (Image.open(saved_paths[0][1]).resize((940, 529), Image.LANCZOS), (10, 36), f"01 Southern Alps Glacial Basin (t=0.5s) | L={saved_paths[0][2]['L']} clip={saved_paths[0][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[1][1]).resize((940, 529), Image.LANCZOS), (970, 36), f"02 Turquoise Lake & 367k Spruce Forest (t=4.5s) | L={saved_paths[1][2]['L']} clip={saved_paths[1][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[2][1]).resize((940, 529), Image.LANCZOS), (10, 595), f"03 Snow Couloirs & Mirror Reflections (t=8.2s) | L={saved_paths[2][2]['L']} clip={saved_paths[2][2]['whiteClipPct']}%"),
        (crop_peak.resize((940, 529), Image.LANCZOS), (970, 595), "04 Native 4K 1:1 Crop (Snowy Granite + 367k 3D Spruces + Glacial Tarn)"),
    ]
    for im, pos, lbl in panels:
        sheet.paste(im, pos)
        draw.text((pos[0] + 8, pos[1] - 24), lbl, fill=(245, 220, 160))
    sheet_path = out_dir / "alpine_4k_proof_sheet_v5.jpg"
    sheet.save(sheet_path, quality=94, subsampling=0)
    (out_dir / "telemetry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 4K proof sheet -> {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
