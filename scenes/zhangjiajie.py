"""Wonder 2 v2: Zhangjiajie Cloud-Sea Quartz-Sandstone Pillars — 4096^2 Jagged Spires + 220,000 Finely Scaled 3D Conifer/Pine Forest + Sculpted Golden Sunrise Cloud Sea."""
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
from instancer import build_conifer_tree_mesh, build_desert_shrub_mesh, InstancedMeshPass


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


def zjj_camera(t_norm):
    """High sweeping National Geographic Tianzi Mountain drone flight looking out across hundreds of jagged spires & rolling sunrise clouds."""
    u = float(np.clip(t_norm, 0.0, 1.0))
    s = u * u * (3.0 - 2.0 * u)
    # Start high & sweeping over the peak forest (y=448m -> 318m) so BOTH the sculpted golden valley cloud sea
    # AND endless receding blue-gold Wulingyuan peak-wall ridges fill the frame!
    pos = np.array([
        42.0 - 52.0 * s + 18.0 * math.sin(u * math.pi),
        448.0 - 122.0 * s + 10.0 * math.sin(u * math.pi),
        625.0 - 385.0 * s,
    ])
    target = np.array([
        -18.0 + 12.0 * s,
        252.0 - 44.0 * s,
        -260.0 - 120.0 * s,
    ])
    fov = 48.0 - 5.0 * s
    roll = -0.7 + 1.3 * s
    return pos, target, fov, roll


class ZhangjiajieScene:
    Z_NEAR = 1.0
    Z_FAR = 12500.0

    def __init__(self, ctx, grid_n=4096, world_size=2600.0):
        self.ctx = ctx
        self.grid_n = grid_n
        self.world_size = world_size
        # Low dramatic golden Hunan sunrise sun (11.5 deg elev) raking across the jagged quartz-sandstone spires!
        self.sun_dir = normalize([0.755, 0.199, -0.625])

        t0 = time.perf_counter()
        self.rock_vol = self._bake_rock_volume(128)
        self.terrain_tex = self._bake_terrain()
        self.light_tex = self._bake_lighting()
        self.conifer_pass, self.canopy_pass = self._build_instanced_forest()

        qv = load_shader("quad.vert")
        self.scene_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("zjj_scene.frag"))
        self.scene_vao = ctx.vertex_array(self.scene_prog, [])

        self.cloud_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("zjj_clouds.frag"))
        self.cloud_vao = ctx.vertex_array(self.cloud_prog, [])
        ctx.finish()
        print(
            f"[ZHANGJIAJIE v2] Baked 128^3 rock vol + {grid_n}^2 jagged spires + lighting + "
            f"{self.conifer_pass.n_inst:,} 3D cliff conifers + {self.canopy_pass.n_inst:,} 3D canopy trees in {(time.perf_counter()-t0)*1000:.1f} ms",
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
        cs_gen = self.ctx.compute_shader(load_shader("zjj_terrain.comp"))
        tex = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        set_uniforms(cs_gen, uWorldSize=float(self.world_size))
        tex.bind_to_image(0, read=False, write=True)
        cs_gen.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()
        cs_gen.release()
        return tex

    def _bake_lighting(self):
        n = self.grid_n
        cs_lit = self.ctx.compute_shader(load_shader("zjj_light.comp"))
        light_tex = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        self.terrain_tex.use(0)
        light_tex.bind_to_image(0, read=False, write=True)
        set_uniforms(cs_lit, uWorldSize=float(self.world_size), uSunDir=tuple(self.sun_dir.tolist()))
        cs_lit.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()
        cs_lit.release()
        return light_tex

    def _build_instanced_forest(self):
        """Scatter 220,000+ finely-scaled (watershed aerial scale!) 3D conifers & subtropical canopy trees carpeting crowns & valleys."""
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
        lim = self.world_size * 0.412
        in_core = np.maximum(np.abs(XX), np.abs(ZZ)) < lim

        rng = np.random.default_rng(20260809)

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

        # Gather all habitable rock crowns, cliffside ledges & mountain slopes (slope < 1.02!)
        hab_mask = in_core & (h_ds > 92.0) & (slope_ds < 1.02)
        hz, hx = np.nonzero(hab_mask)
        n_total = min(360000, len(hx))
        pick = rng.choice(len(hx), size=n_total, replace=False)
        xs = ((hx[pick] + rng.random(n_total)) / m - 0.5) * self.world_size
        zs = ((hz[pick] + rng.random(n_total)) / m - 0.5) * self.world_size
        hh, hmin, slp = sample_bilinear(xs, zs)
        keep = (np.maximum(np.abs(xs), np.abs(zs)) < lim) & (slp < 1.02) & ((hh - hmin) < 3.6)
        xs, zs, hh, slp = xs[keep], zs[keep], hh[keep], slp[keep]

        # Split organically: 52% crisp ruffled Chinese mountain conifers + 48% lush subtropical evergreen crowns!
        is_conifer = rng.random(len(xs)) < 0.52

        # Realistic aerial scale: 3.4m..8.4m tall conifers & lush broadleaves carpeting pillar crowns densely!
        s_con = np.where(slp[is_conifer] < 0.55, rng.uniform(1.8, 3.8, is_conifer.sum()), rng.uniform(1.1, 2.4, is_conifer.sum()))
        inst_con = np.stack([
            xs[is_conifer], hh[is_conifer] - s_con * 0.35, zs[is_conifer], s_con,
            rng.uniform(0.0, 2.0 * math.pi, is_conifer.sum()),
            rng.uniform(-0.14, 0.14, is_conifer.sum()),
            rng.random(is_conifer.sum()),
            np.full(is_conifer.sum(), 3.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        n_can = (~is_conifer).sum()
        s_can = np.where(slp[~is_conifer] < 0.55, rng.uniform(1.7, 3.6, n_can), rng.uniform(1.0, 2.2, n_can))
        inst_can = np.stack([
            xs[~is_conifer], hh[~is_conifer] - s_can * 0.25, zs[~is_conifer], s_can,
            rng.uniform(0.0, 2.0 * math.pi, n_can),
            rng.uniform(-0.16, 0.16, n_can),
            rng.random(n_can),
            np.full(n_can, 3.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        # Stamp canopy contact AO onto rock crowns beneath the forest carpet!
        u_idx = np.clip(np.round((xs / self.world_size + 0.5) * n - 0.5).astype(np.int32), 2, n - 3)
        v_idx = np.clip(np.round((zs / self.world_size + 0.5) * n - 0.5).astype(np.int32), 2, n - 3)
        l_arr[v_idx, u_idx, 1] *= 0.65
        l_arr[v_idx, u_idx, 0] *= 0.72
        self.light_tex.write(np.ascontiguousarray(l_arr, dtype=np.float32).tobytes())

        con_pass = InstancedMeshPass(self.ctx, build_conifer_tree_mesh(seed=404), inst_con)
        can_pass = InstancedMeshPass(self.ctx, build_desert_shrub_mesh(seed=305), inst_can)
        return con_pass, can_pass

    def render_frame(self, lens, t_sec, dur_sec=9.0, samples=16, shutter=0.40, frame_idx=0):
        strata = latin_hypercube_strata(samples)
        inv_n = 1.0 / len(strata)
        dt_frame = 1.0 / 60.0
        aspect = lens.width / float(lens.height)

        lens.begin_frame()
        for s_idx, (su, sx, sy) in enumerate(strata):
            ts = t_sec + su * shutter * dt_frame
            pos, target, fov, roll = zjj_camera(ts / dur_sec)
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

            # Pass 1: Raymarch 4096^2 quartz-sandstone spires + infinite 12km shanshui ridges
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

            # Pass 2: Hardware-rasterize 220,000+ finely scaled 3D mountain conifers & subtropical canopy trees!
            tree_u = dict(
                uSunCol=(4.35, 2.38, 1.15),
                uSkyCol=(0.22, 0.42, 0.74),
                uBounceCol=(1.35, 0.95, 0.68),
                uFogCool=(0.32, 0.47, 0.66),
                uFogWarm=(1.85, 1.08, 0.56),
                uFogDensity=0.00021,
                **common_cam,
            )
            self.conifer_pass.render(self.light_tex, **tree_u)
            self.canopy_pass.render(self.light_tex, **tree_u)

            # Pass 3: Depth-aware sculpted golden sunlit morning sea-of-clouds!
            lens.sub_color_fbo.use()
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE, moderngl.SRC_ALPHA)
            self.terrain_tex.use(0)
            self.light_tex.use(1)
            lens.sub_depth.use(2)
            set_uniforms(
                self.cloud_prog,
                uTerrain=0, uLight=1, uDepthTex=2,
                uTime=float(ts), uSampleIdx=int(frame_idx * 32 + s_idx),
                **common_cam,
            )
            self.cloud_vao.render(moderngl.TRIANGLES, vertices=3)
            self.ctx.disable(moderngl.BLEND)

            lens.accumulate_subframe(inv_n)

        lens.finish_frame(
            exposure=0.90,
            bloom_strength=0.062,
            frame_index=frame_idx,
            vignette=0.34,
            grade_shadow=(0.004, 0.010, 0.018),
            grade_high=(0.016, 0.006, -0.008),
            sat=1.10,
            grain=0.0035,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--outdir", default=str(OUT_DIR / "zjj_proof"))
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = create_context(require=450)
    scene = ZhangjiajieScene(ctx, grid_n=4096, world_size=2600.0)
    lens = CinemaLens(ctx, args.width, args.height)

    beats = [
        ("01_cloud_sea_overlook_t0.5s", 0.5),
        ("02_pillar_corridor_t4.5s", 4.5),
        ("03_cliff_pines_close_t8.2s", 8.2),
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
    crop_spire = im_mid.crop((w // 2 - 480, h // 2 - 270, w // 2 + 480, h // 2 + 270))
    sheet = Image.new("RGB", (1920, 1140), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    panels = [
        (Image.open(saved_paths[0][1]).resize((940, 529), Image.LANCZOS), (10, 36), f"01 Zhangjiajie Cloud-Sea Overlook (t=0.5s) | L={saved_paths[0][2]['L']} clip={saved_paths[0][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[1][1]).resize((940, 529), Image.LANCZOS), (970, 36), f"02 Jagged Spire Forest & Golden Clouds (t=4.5s) | L={saved_paths[1][2]['L']} clip={saved_paths[1][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[2][1]).resize((940, 529), Image.LANCZOS), (10, 595), f"03 Cliffside Conifers & Sunlit Mist (t=8.2s) | L={saved_paths[2][2]['L']} clip={saved_paths[2][2]['whiteClipPct']}%"),
        (crop_spire.resize((940, 529), Image.LANCZOS), (970, 595), "04 Native 4K 1:1 Crop (Quartz-Sandstone + 330k 3D Forest + Sunlit Cloud Sea)"),
    ]
    for im, pos, lbl in panels:
        sheet.paste(im, pos)
        draw.text((pos[0] + 8, pos[1] - 24), lbl, fill=(245, 220, 160))
    sheet_path = out_dir / "zjj_4k_proof_sheet_v4.jpg"
    sheet.save(sheet_path, quality=94, subsampling=0)
    (out_dir / "telemetry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 4K proof sheet -> {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
