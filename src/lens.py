"""Linear-light HDR Latin-Hypercube subframe accumulator, 7-level optical bloom, and filmic lens finish."""
from functools import lru_cache
import numpy as np
from PIL import Image
import moderngl

from engine import clamp_tex, load_shader, set_uniforms


@lru_cache(None)
def latin_hypercube_strata(n):
    """Return n stratified 3D samples (shutter_u in [-0.5,0.5], subpixel_x, subpixel_y)."""
    if n <= 1:
        return ((0.0, 0.0, 0.0),)
    idx = np.arange(n, dtype=np.float64)
    t = (idx + 0.5) / n - 0.5
    rng = np.random.default_rng(20261214 + n * 97)
    i, j = np.triu_indices(n, 1)

    def torus_d2(a):
        b = np.abs(a[..., i] - a[..., j])
        return np.minimum(b, 1.0 - b) ** 2

    et = torus_d2(t)
    best_score = np.inf
    best_x = t.copy()
    best_y = t.copy()
    for _ in range(12):
        rx = t[np.argsort(rng.random((256, n)), axis=1)]
        ry = t[np.argsort(rng.random((256, n)), axis=1)]
        ex = torus_d2(rx)
        ey = torus_d2(ry)
        score = (
            0.08 / (0.003 + ex + ey) ** 2
            + 0.02 / (0.003 + ex + et) ** 2
            + 0.02 / (0.003 + ey + et) ** 2
            + 1.0 / (0.004 + ex + ey + et) ** 2
        ).sum(axis=-1)
        k = int(np.argmin(score))
        if score[k] < best_score:
            best_score = float(score[k])
            best_x = rx[k].copy()
            best_y = ry[k].copy()
    return tuple(zip(t.tolist(), best_x.tolist(), best_y.tolist()))


class CinemaLens:
    """Accumulates linear HDR subframes -> 7-level optical bloom pyramid -> filmic color grading."""

    def __init__(self, ctx, width, height):
        self.ctx = ctx
        self.width = width
        self.height = height

        qv = load_shader("quad.vert")
        self.gather_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("gather.frag"))
        self.blur_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("blur.frag"))
        self.post_prog = ctx.program(vertex_shader=qv, fragment_shader=load_shader("post.frag"))

        self.gather_vao = ctx.vertex_array(self.gather_prog, [])
        self.blur_vao = ctx.vertex_array(self.blur_prog, [])
        self.post_vao = ctx.vertex_array(self.post_prog, [])

        # Linear HDR subframe render target + sampleable hardware depth texture (for hybrid raymarch + 3D trees + volumetric cloud sea)
        self.sub_tex = clamp_tex(ctx.texture((width, height), 4, dtype="f2"))
        self.sub_depth = clamp_tex(ctx.depth_texture((width, height)), linear=False)
        self.sub_fbo = ctx.framebuffer([self.sub_tex], depth_attachment=self.sub_depth)
        self.sub_color_fbo = ctx.framebuffer([self.sub_tex])

        self.accum_tex = clamp_tex(ctx.texture((width, height), 4, dtype="f4"))
        self.accum_fbo = ctx.framebuffer([self.accum_tex])

        # 7-level optical bloom pyramid
        self.pyramid = []
        for level in range(1, 8):
            pw = max(2, width >> level)
            ph = max(2, height >> level)
            t = clamp_tex(ctx.texture((pw, ph), 4, dtype="f2"))
            self.pyramid.append((t, ctx.framebuffer([t])))

        # Final 8-bit sRGB output FBO
        self.out_tex = clamp_tex(ctx.texture((width, height), 4, dtype="f1"))
        self.out_fbo = ctx.framebuffer([self.out_tex])

    def begin_frame(self):
        self.accum_fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)

    def accumulate_subframe(self, inv_samples):
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self.accum_fbo.use()
        self.sub_tex.use(0)
        set_uniforms(self.gather_prog, subImg=0, weight=float(inv_samples))
        self.gather_vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.disable(moderngl.BLEND)

    def finish_frame(self, exposure=1.0, bloom_strength=0.075, frame_index=0, vignette=0.45,
                     grade_shadow=(0.008, 0.015, 0.024), grade_high=(0.012, 0.005, -0.010),
                     sat=1.06, grain=0.0045):
        # Build 7-level optical bloom pyramid
        prev = self.accum_tex
        for idx, (ptex, pfbo) in enumerate(self.pyramid):
            pfbo.use()
            prev.use(0)
            set_uniforms(self.blur_prog, level=0, first=int(idx == 0))
            self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            prev = ptex

        # Final optical post-processing pass
        self.out_fbo.use()
        self.accum_tex.use(0)
        for idx, (ptex, _) in enumerate(self.pyramid):
            ptex.use(idx + 1)
        set_uniforms(
            self.post_prog,
            sourceImg=0,
            blurA=1, blurB=2, blurC=3, blurD=4, blurE=5, blurF=6, blurG=7,
            exposure=float(exposure),
            bloomStrength=float(bloom_strength),
            frameIndex=int(frame_index),
            vignette=float(vignette),
            gradeShadow=tuple(grade_shadow),
            gradeHigh=tuple(grade_high),
            saturation=float(sat),
            grainAmt=float(grain),
        )
        self.post_vao.render(moderngl.TRIANGLES, vertices=3)

    def read_rgb_u8(self):
        raw = self.out_fbo.read(components=3, alignment=1)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))[::-1]
        return np.ascontiguousarray(arr)

    def save_image(self, path, quality=94):
        arr = self.read_rgb_u8()
        im = Image.fromarray(arr)
        im.save(str(path), quality=quality, subsampling=0)
        # Compute clean telemetry
        sub = arr[::8, ::8].astype(np.float32) / 255.0
        luma = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
        mx = sub.max(axis=-1)
        mn = sub.min(axis=-1)
        sat_mean = float(((mx - mn) / (mx + 1e-6)).mean())
        clip_pct = float((luma > 0.992).mean() * 100.0)
        blk_pct = float((luma < 0.012).mean() * 100.0)
        return {
            "L": round(float(luma.mean()), 4),
            "std": round(float(luma.std()), 4),
            "sat": round(sat_mean, 4),
            "whiteClipPct": round(clip_pct, 3),
            "blackPct": round(blk_pct, 3),
            "rgbMean": [round(float(sub[..., c].mean()), 4) for c in range(3)],
        }
