"""GPU 2D-IFFT 3-band JONSWAP/Phillips ocean wave spectrum synthesizer with verified finite RMS wave height."""
import math
import numpy as np
import moderngl

from engine import load_shader


def _init_spectrum(n, domain_m, wind_speed, wind_dir_rad, target_rms_m, min_wl, max_wl, seed):
    """Build initial complex directional Phillips/JONSWAP wave amplitudes normalized to exact target RMS height (m)."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n, d=domain_m / n) * (2.0 * math.pi)
    ky = np.fft.fftfreq(n, d=domain_m / n) * (2.0 * math.pi)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    K = np.hypot(KX, KY)
    g = 9.81
    L = (wind_speed ** 2) / g
    wdir = np.array([math.cos(wind_dir_rad), math.sin(wind_dir_rad)], dtype=np.float64)

    valid = K >= 1e-4
    k_safe = np.where(valid, K, 1.0)
    kdotw = (KX * wdir[0] + KY * wdir[1]) / k_safe
    k_min = 2.0 * math.pi / max_wl
    k_max = 2.0 * math.pi / min_wl
    bp = np.exp(-((k_min / k_safe) ** 2)) * np.exp(-((k_safe / k_max) ** 2))

    # Realistic directional North Atlantic wind-wave spectrum
    ph = np.exp(-1.0 / ((k_safe * L) ** 2 + 1e-9)) / (k_safe ** 3.6)
    dir_fac = np.where(kdotw > 0.0, kdotw ** 2 + 0.18, 0.10 * (kdotw ** 2 + 0.06))
    P = np.where(valid, ph * dir_fac * bp, 0.0)

    # Deep-water gravity + capillary dispersion
    omega = np.sqrt(g * K * (1.0 + (K / 363.0) ** 2))
    g_re = rng.standard_normal((n, n))
    g_im = rng.standard_normal((n, n))
    amp = np.sqrt(np.maximum(P * 0.5, 0.0))
    h0 = (g_re + 1j * g_im) * amp

    # Exact Parseval normalization matching spectrum.comp's output (which divides final 2D IFFT by FFT_N)
    test_field = np.fft.ifft2(h0).real * n * math.sqrt(2.0)
    cur_rms = float(np.std(test_field)) + 1e-12
    h0 *= (target_rms_m / cur_rms)

    packed = np.stack([
        h0.real.astype(np.float32),
        h0.imag.astype(np.float32),
        omega.astype(np.float32),
        np.zeros((n, n), dtype=np.float32),
    ], axis=-1)
    return packed


class OceanFFT:
    """Synthesizes 3 cascading real-time GPU FFT ocean wave fields (height, slopeX, slopeZ, crestFoam)."""

    def __init__(self, ctx, n=256, wind_speed=19.0, wind_dir_deg=208.0):
        self.ctx = ctx
        self.n = n
        bits = int(round(math.log2(n)))
        defs = f"#define FFT_N {n}\n#define FFT_BITS {bits}"
        self.fft_cs = ctx.compute_shader(load_shader("spectrum.comp", defs))
        self.norm_cs = ctx.compute_shader(load_shader("sea_normal.comp", defs))

        wind_rad = math.radians(wind_dir_deg)
        # 3 physically calibrated North Atlantic cascades with exact target RMS heights
        self.specs = [
            # (domain_m, target_rms_m, min_wl, max_wl, seed)
            (220.0, 0.82, 18.0, 220.0, 901),  # Heavy North Atlantic rolling swells (~2.6m peak-to-trough)
            (46.0,  0.22, 3.0,  32.0,  902),  # Crisp choppy wind waves
            (9.5,   0.048, 0.25, 5.2,  903),  # Fine sparkling capillary ripples
        ]
        self.h0_texs = []
        self.out_texs = []
        for dom, rms_m, wl0, wl1, seed in self.specs:
            arr = _init_spectrum(n, dom, wind_speed, wind_rad, rms_m, wl0, wl1, seed)
            h0_tex = ctx.texture((n, n), 4, arr.tobytes(), dtype="f4")
            h0_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.h0_texs.append(h0_tex)

            # IMPORTANT OpenGL 4.5 rule: start with LINEAR filter so the texture is complete BEFORE imageStore!
            # We call build_mipmaps() after writing level 0, then enable LINEAR_MIPMAP_LINEAR.
            out_tex = ctx.texture((n, n), 4, dtype="f2")
            out_tex.repeat_x = True
            out_tex.repeat_y = True
            out_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.out_texs.append(out_tex)

        self.temp_a = ctx.texture((n, n), 2, dtype="f4")
        self.temp_a.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.temp_b = ctx.texture((n, n), 2, dtype="f4")
        self.temp_b.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._mipmaps_ready = False

        # Verify actual GPU FFT RMS height & slopes once on init (fail fast if ever NaN!)
        self.step(10.0)
        ctx.finish()
        b0 = np.frombuffer(self.out_texs[0].read(), dtype=np.float16).reshape((n, n, 4)).astype(np.float32)
        b1 = np.frombuffer(self.out_texs[1].read(), dtype=np.float16).reshape((n, n, 4)).astype(np.float32)
        b2 = np.frombuffer(self.out_texs[2].read(), dtype=np.float16).reshape((n, n, 4)).astype(np.float32)
        assert np.isfinite(b0).all() and np.isfinite(b1).all() and np.isfinite(b2).all(), "OceanFFT produced NaN/Inf!"
        assert b0[..., 0].std() > 0.1, f"OceanFFT swell_rms too small: {b0[...,0].std()}"
        print(
            f"[OCEAN FFT] Verified GPU waves: swell_rms={b0[...,0].std():.3f}m (slope={np.hypot(b0[...,1],b0[...,2]).std():.3f}, crest={b0[...,3].max():.2f}), "
            f"chop_rms={b1[...,0].std():.3f}m (slope={np.hypot(b1[...,1],b1[...,2]).std():.3f}, crest={b1[...,3].max():.2f}), "
            f"cap_rms={b2[...,0].std():.3f}m",
            flush=True,
        )

    def step(self, time_sec):
        n = self.n
        self.fft_cs["uTime"].value = float(time_sec)
        for h0, out, spec in zip(self.h0_texs, self.out_texs, self.specs):
            dom = spec[0]
            h0.use(0)
            self.fft_cs["uPass"].value = 0
            self.temp_a.bind_to_image(0, read=False, write=True)
            self.fft_cs.run(1, n, 1)
            self.ctx.memory_barrier()

            self.temp_a.use(1)
            self.fft_cs["uPass"].value = 1
            self.temp_b.bind_to_image(0, read=False, write=True)
            self.fft_cs.run(1, n, 1)
            self.ctx.memory_barrier()

            self.temp_b.use(0)
            out.bind_to_image(0, read=False, write=True)
            self.norm_cs["uCellSize"].value = float(dom / n)
            self.norm_cs.run(n // 16, n // 16, 1)
            self.ctx.memory_barrier()
            out.build_mipmaps(0, 6)
            if not self._mipmaps_ready:
                out.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self._mipmaps_ready = True
