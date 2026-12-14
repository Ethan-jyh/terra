"""Wonder 1 v2: Grand Canyon / Horseshoe Bend Sunrise — Iconic C1 Horseshoe Meander + Crisp Raytraced River Mirror + Clumped Desert Flora & Talus Boulders."""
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
from instancer import build_desert_shrub_mesh, build_sandstone_boulder_mesh, InstancedMeshPass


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


def canyon_camera(t_norm):
    """Iconic National Geographic drone glide over Horseshoe Bend: full unbroken 270-deg emerald loop + ~22% sunrise sky & mesas."""
    u = float(np.clip(t_norm, 0.0, 1.0))
    s = u * u * (3.0 - 2.0 * u)
    # Positioned slightly higher & closer over the South Rim overlook so the ENTIRE front apex of the emerald river (z=+248)
    # curves visibly right below the rim while keeping ~22% glowing Arizona sunrise sky & Vermilion Cliffs mesas at top!
    pos = np.array([
        -32.0 + 64.0 * s + 14.0 * math.sin(u * math.pi),
        486.0 - 178.0 * s + 10.0 * math.sin(u * math.pi),
        665.0 - 305.0 * s,
    ])
    target = np.array([
        6.0 - 8.0 * s,
        196.0 - 94.0 * s,
        -95.0 - 45.0 * s,
    ])
    fov = 56.0 - 9.0 * s
    roll = -0.5 + 1.0 * s
    return pos, target, fov, roll


class CanyonScene:
    Z_NEAR = 1.0
    Z_FAR = 15000.0

    def __init__(self, ctx, grid_n=4096, world_size=2600.0):
        self.ctx = ctx
        self.grid_n = grid_n
        self.world_size = world_size
        # Low golden Arizona sunrise (13.2 deg elev) raking diagonally across Horseshoe Bend from ENE!
        self.sun_dir = normalize([0.785, 0.228, -0.576])

        t0 = time.perf_counter()
        self.rock_vol = self._bake_rock_volume(128)
        self.terrain_tex = self._bake_terrain()
        self.light_tex = self._bake_lighting()

        self.shrub_pass, self.boulder_pass = self._build_instanced_flora_and_boulders()

        qv = load_shader("quad.vert")
        self.scene_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("canyon_scene.frag"))
        self.scene_vao = ctx.vertex_array(self.scene_prog, [])
        ctx.finish()
        print(
            f"[CANYON v3] Baked 128^3 rock volume + {grid_n}^2 canyon + 2-pass radiosity + "
            f"{self.shrub_pass.n_inst:,} 3D desert shrubs + {self.boulder_pass.n_inst:,} 3D boulders in {(time.perf_counter()-t0)*1000:.1f} ms",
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
        cs_gen = self.ctx.compute_shader(load_shader("canyon_terrain.comp"))
        cs_ero = self.ctx.compute_shader(load_shader("canyon_erode.comp"))

        tex_a = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        tex_b = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))

        set_uniforms(cs_gen, uWorldSize=float(self.world_size))
        tex_a.bind_to_image(0, read=False, write=True)
        cs_gen.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()

        set_uniforms(cs_ero, uCellSize=float(self.world_size / n))
        for it in range(24):
            src, dst = (tex_a, tex_b) if (it % 2 == 0) else (tex_b, tex_a)
            src.use(0)
            dst.bind_to_image(0, read=False, write=True)
            set_uniforms(cs_ero, uIter=it)
            cs_ero.run(n // 16, n // 16, 1)
            self.ctx.memory_barrier()

        tex_b.release()
        cs_gen.release()
        cs_ero.release()
        return tex_a

    def _bake_lighting(self):
        n = self.grid_n
        cs_lit = self.ctx.compute_shader(load_shader("canyon_light.comp"))
        tex_0 = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))
        tex_1 = clamp_tex(self.ctx.texture((n, n), 4, dtype="f4"))

        self.terrain_tex.use(0)
        tex_0.bind_to_image(0, read=False, write=True)
        set_uniforms(cs_lit, uWorldSize=float(self.world_size), uSunDir=tuple(self.sun_dir.tolist()), uPass=0)
        cs_lit.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()

        self.terrain_tex.use(0)
        tex_0.use(1)
        tex_1.bind_to_image(0, read=False, write=True)
        set_uniforms(cs_lit, uWorldSize=float(self.world_size), uSunDir=tuple(self.sun_dir.tolist()), uPass=1)
        cs_lit.run(n // 16, n // 16, 1)
        self.ctx.memory_barrier()

        tex_0.release()
        cs_lit.release()
        return tex_1

    def _build_instanced_flora_and_boulders(self):
        """Bilinear-exact placement strictly inside the unblended terrain domain (< 0.415 * world_size -> ZERO floating horizon specks!)."""
        n = self.grid_n
        t_arr = np.frombuffer(self.terrain_tex.read(), dtype=np.float32).reshape((n, n, 4))
        l_arr = np.frombuffer(self.light_tex.read(), dtype=np.float32).reshape((n, n, 4)).copy()

        ds = 4
        ts = t_arr[::ds, ::ds]
        m = ts.shape[0]
        cell = self.world_size / n
        cell_ds = cell * ds
        h_ds = ts[..., 0]
        bank_ds = ts[..., 1]
        scree_ds = ts[..., 2]

        gy, gx = np.gradient(h_ds, cell_ds)
        slope_ds = np.hypot(gx, gy)

        # Strict inner domain mask (max(|x|, |z|) < 0.412 * world_size so height NEVER disagrees with farPlateauH blend!)
        coords = ((np.arange(m) + 0.5) / m - 0.5) * self.world_size
        XX, ZZ = np.meshgrid(coords, coords)
        in_core = np.maximum(np.abs(XX), np.abs(ZZ)) < (self.world_size * 0.412)
        lim = self.world_size * 0.412

        rng = np.random.default_rng(20260419)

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
            bk = t_arr[z0, x0, 1]
            dhx = (t_arr[z0, x0 + 2, 0] - t_arr[z0, x0 - 2, 0]) / (4.0 * cell)
            dhz = (t_arr[z0 + 2, x0, 0] - t_arr[z0 - 2, x0, 0]) / (4.0 * cell)
            slp = np.hypot(dhx, dhz)
            return hh, h_min, bk, slp

        # 1. Sparse, naturally scaled Desert Sagebrush & Scrub Junipers on flat upper plateau rim
        rim_mask = in_core & (h_ds > 240.0) & (slope_ds < 0.22) & (bank_ds > 35.0)
        rz, rx = np.nonzero(rim_mask)
        n_rim = min(14000, len(rx))
        pick = rng.choice(len(rx), size=n_rim, replace=False)
        xs_rim = ((rx[pick] + rng.random(n_rim)) / m - 0.5) * self.world_size
        zs_rim = ((rz[pick] + rng.random(n_rim)) / m - 0.5) * self.world_size
        clump_rim = (np.sin(xs_rim * 0.021 + np.cos(zs_rim * 0.017) * 2.1) * np.cos(zs_rim * 0.025) > -0.15)
        xs_rim, zs_rim = xs_rim[clump_rim], zs_rim[clump_rim]
        hh, h_min, bk, slp = sample_bilinear(xs_rim, zs_rim)
        keep = (np.maximum(np.abs(xs_rim), np.abs(zs_rim)) < lim) & (hh > 238.0) & (slp < 0.24) & ((hh - h_min) < 1.1) & (bk > 32.0)
        xs_rim, zs_rim, hh = xs_rim[keep], zs_rim[keep], hh[keep]
        scales_rim = rng.uniform(0.60, 1.75, len(xs_rim)) * (0.72 + 0.55 * rng.random(len(xs_rim)) ** 2)
        inst_rim = np.stack([
            xs_rim, hh - scales_rim * 0.28, zs_rim, scales_rim,
            rng.uniform(0.0, 2.0 * math.pi, len(xs_rim)),
            rng.uniform(-0.10, 0.10, len(xs_rim)),
            rng.random(len(xs_rim)),
            np.zeros(len(xs_rim), dtype=np.float32),
        ], axis=-1).astype(np.float32)

        # 2. Organic Clumped Riverbank Tamarisk ONLY on sheltered inner alluvial sandbars
        bank_mask = in_core & (h_ds > 0.4) & (h_ds < 7.5) & (bank_ds > 1.5) & (bank_ds < 24.0) & (slope_ds < 0.28)
        bz, bx = np.nonzero(bank_mask)
        if len(bx) > 0:
            n_bank = min(3200, len(bx) * 2)
            pick_b = rng.integers(0, len(bx), size=n_bank)
            xs_b = ((bx[pick_b] + rng.random(n_bank)) / m - 0.5) * self.world_size
            zs_b = ((bz[pick_b] + rng.random(n_bank)) / m - 0.5) * self.world_size
            patch = (
                np.sin(xs_b * 0.024 + 0.8) * np.cos(zs_b * 0.021 - 0.5)
                + 0.6 * np.sin((xs_b + zs_b) * 0.045)
            )
            clump_b = patch > 0.58
            xs_b, zs_b = xs_b[clump_b], zs_b[clump_b]
            hh_b, hmin_b, bk_b, slp_b = sample_bilinear(xs_b, zs_b)
            keep_b = (np.maximum(np.abs(xs_b), np.abs(zs_b)) < lim) & (hh_b > 0.35) & (hh_b < 7.0) & (bk_b > 1.8) & (bk_b < 22.0) & (slp_b < 0.30) & ((hh_b - hmin_b) < 1.2)
            xs_b, zs_b, hh_b = xs_b[keep_b], zs_b[keep_b], hh_b[keep_b]
            scales_b = rng.uniform(1.1, 2.7, len(xs_b))
            inst_bank = np.stack([
                xs_b, hh_b - scales_b * 0.25, zs_b, scales_b,
                rng.uniform(0.0, 2.0 * math.pi, len(xs_b)),
                rng.uniform(-0.14, 0.14, len(xs_b)),
                rng.random(len(xs_b)),
                np.ones(len(xs_b), dtype=np.float32),
            ], axis=-1).astype(np.float32)
            shrub_inst = np.concatenate([inst_rim, inst_bank], axis=0)
        else:
            shrub_inst = inst_rim

        # 3. High-detail Fallen Red-Sandstone Boulders (larger on deep talus cones, finer natural desert rocks on upper rim!)
        bould_mask = in_core & (((scree_ds > 0.22) & (h_ds > 0.25) & (h_ds < 95.0) & (slope_ds < 0.92)) | ((h_ds > 242.0) & (slope_ds > 0.14) & (slope_ds < 0.44)))
        oz, ox = np.nonzero(bould_mask)
        n_bld = min(22000, len(ox))
        pick_o = rng.choice(len(ox), size=n_bld, replace=False)
        xs_o = ((ox[pick_o] + rng.random(n_bld)) / m - 0.5) * self.world_size
        zs_o = ((oz[pick_o] + rng.random(n_bld)) / m - 0.5) * self.world_size
        hh_o, hmin_o, bk_o, slp_o = sample_bilinear(xs_o, zs_o)
        keep_o = (np.maximum(np.abs(xs_o), np.abs(zs_o)) < lim) & (hh_o > 0.15) & (bk_o > 0.3) & (slp_o < 0.94) & ((hh_o - hmin_o) < 2.8)
        xs_o, zs_o, hh_o = xs_o[keep_o], zs_o[keep_o], hh_o[keep_o]
        is_rim = hh_o > 200.0
        base_s = np.where(is_rim, rng.uniform(0.45, 1.45, len(xs_o)), rng.uniform(0.85, 3.2, len(xs_o)))
        scales_o = base_s * (0.55 + 0.85 * rng.random(len(xs_o)) ** 2.2)
        boulder_inst = np.stack([
            xs_o, hh_o - scales_o * 0.32, zs_o, scales_o,
            rng.uniform(0.0, 2.0 * math.pi, len(xs_o)),
            rng.uniform(-0.35, 0.35, len(xs_o)),
            rng.random(len(xs_o)),
            np.full(len(xs_o), 2.0, dtype=np.float32),
        ], axis=-1).astype(np.float32)

        all_inst = np.concatenate([shrub_inst, boulder_inst], axis=0)
        sx_dir = -self.sun_dir[0] / max(0.20, self.sun_dir[1])
        sz_dir = -self.sun_dir[2] / max(0.20, self.sun_dir[1])
        for frac, att_sh, att_ao in [
            (0.00, 0.58, 0.56),
            (0.45, 0.45, 0.80),
            (0.95, 0.52, 0.94),
            (1.55, 0.68, 1.00),
        ]:
            px = all_inst[:, 0] + sx_dir * all_inst[:, 3] * 0.50 * frac
            pz = all_inst[:, 2] + sz_dir * all_inst[:, 3] * 0.50 * frac
            u = np.clip(np.round((px / self.world_size + 0.5) * n - 0.5).astype(np.int32), 1, n - 2)
            v = np.clip(np.round((pz / self.world_size + 0.5) * n - 0.5).astype(np.int32), 1, n - 2)
            for dz in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    w = 1.0 if (dx == 0 and dz == 0) else 0.50
                    l_arr[v + dz, u + dx, 0] *= (1.0 - (1.0 - att_sh) * w)
                    if att_ao < 1.0:
                        l_arr[v + dz, u + dx, 1] *= (1.0 - (1.0 - att_ao) * w)

        self.light_tex.write(np.ascontiguousarray(l_arr, dtype=np.float32).tobytes())

        shrub_pass = InstancedMeshPass(self.ctx, build_desert_shrub_mesh(seed=101), shrub_inst)
        boulder_pass = InstancedMeshPass(self.ctx, build_sandstone_boulder_mesh(seed=202), boulder_inst)
        return shrub_pass, boulder_pass

    def render_frame(self, lens, t_sec, dur_sec=9.0, samples=16, shutter=0.40, frame_idx=0):
        strata = latin_hypercube_strata(samples)
        inv_n = 1.0 / len(strata)
        dt_frame = 1.0 / 60.0
        aspect = lens.width / float(lens.height)

        lens.begin_frame()
        for s_idx, (su, sx, sy) in enumerate(strata):
            ts = t_sec + su * shutter * dt_frame
            pos, target, fov, roll = canyon_camera(ts / dur_sec)
            right, up, fwd = camera_basis(pos, target, roll)
            tan_half = math.tan(math.radians(fov * 0.5))

            lens.sub_fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.depth_func = "1"  # GL_ALWAYS -> write exact raymarched terrain depth!

            self.terrain_tex.use(0)
            self.light_tex.use(1)
            self.rock_vol.use(5)
            set_uniforms(
                self.scene_prog,
                uTerrain=0, uLight=1, uRockVol=5,
                uCamPos=tuple(pos.tolist()),
                uCamRight=tuple(right.tolist()),
                uCamUp=tuple(up.tolist()),
                uCamFwd=tuple(fwd.tolist()),
                uTanHalfFov=float(tan_half),
                uAspect=float(aspect),
                uSubpixel=(float(sx), float(sy)),
                uRes=(float(lens.width), float(lens.height)),
                uTime=float(ts),
                uWorldSize=float(self.world_size),
                uSunDir=tuple(self.sun_dir.tolist()),
                uSampleIdx=int(frame_idx * 32 + s_idx),
                uZNear=float(self.Z_NEAR),
                uZFar=float(self.Z_FAR),
            )
            self.scene_vao.render(moderngl.TRIANGLES, vertices=3)

            inst_u = dict(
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
                uSunDir=tuple(self.sun_dir.tolist()),
                uSunCol=(3.95, 2.20, 1.15),
                uSkyCol=(0.24, 0.43, 0.76),
                uBounceCol=(1.62, 0.58, 0.23),
                uFogCool=(0.38, 0.50, 0.70),
                uFogWarm=(1.55, 0.88, 0.48),
                uWorldSize=float(self.world_size),
                uFogDensity=0.000072,
            )
            self.shrub_pass.render(self.light_tex, **inst_u)
            self.boulder_pass.render(self.light_tex, **inst_u)

            lens.accumulate_subframe(inv_n)

        lens.finish_frame(
            exposure=0.92,
            bloom_strength=0.050,
            frame_index=frame_idx,
            vignette=0.32,
            grade_shadow=(0.003, 0.005, 0.015),
            grade_high=(0.015, 0.005, -0.006),
            sat=1.06,
            grain=0.0035,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--outdir", default=str(OUT_DIR / "canyon_proof"))
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = create_context(require=450)
    scene = CanyonScene(ctx, grid_n=4096, world_size=2600.0)
    lens = CinemaLens(ctx, args.width, args.height)

    beats = [
        ("01_horseshoe_overlook_t0.5s", 0.5),
        ("02_canyon_glide_t4.5s", 4.5),
        ("03_emerald_river_t8.2s", 8.2),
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
    crop_wall = im_mid.crop((w // 2 - 480, h // 2 - 140, w // 2 + 480, h // 2 + 400))
    sheet = Image.new("RGB", (1920, 1140), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    panels = [
        (Image.open(saved_paths[0][1]).resize((940, 529), Image.LANCZOS), (10, 36), f"01 Horseshoe Bend Sunrise Overlook (t=0.5s) | L={saved_paths[0][2]['L']} clip={saved_paths[0][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[1][1]).resize((940, 529), Image.LANCZOS), (970, 36), f"02 Canyon Wall Strata & Mirror River (t=4.5s) | L={saved_paths[1][2]['L']} clip={saved_paths[1][2]['whiteClipPct']}%"),
        (Image.open(saved_paths[2][1]).resize((940, 529), Image.LANCZOS), (10, 595), f"03 Deep Gorge Approach & Sandbar (t=8.2s) | L={saved_paths[2][2]['L']} clip={saved_paths[2][2]['whiteClipPct']}%"),
        (crop_wall.resize((940, 529), Image.LANCZOS), (970, 595), "04 Native 4K 1:1 Crop (Navajo Sandstone + Varnish + Emerald River Mirror)"),
    ]
    for im, pos, lbl in panels:
        sheet.paste(im, pos)
        draw.text((pos[0] + 8, pos[1] - 24), lbl, fill=(245, 220, 160))
    sheet_path = out_dir / "canyon_4k_proof_sheet_v3.jpg"
    sheet.save(sheet_path, quality=94, subsampling=0)
    (out_dir / "telemetry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 4K proof sheet -> {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
