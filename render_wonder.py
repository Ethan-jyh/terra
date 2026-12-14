"""Render any TERRA wonder directly from GPU framebuffer into a high-bitrate native 4K60 MP4 via zero-copy FFmpeg pipe."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scenes"))

from engine import create_context, OUT_DIR
from lens import CinemaLens


def build_scene(ctx, wonder, grid_n=4096):
    if wonder == "canyon":
        from canyon import CanyonScene
        return CanyonScene(ctx, grid_n=grid_n, world_size=2600.0)
    if wonder == "zhangjiajie":
        from zhangjiajie import ZhangjiajieScene
        return ZhangjiajieScene(ctx, grid_n=grid_n, world_size=2600.0)
    if wonder == "alpine":
        from alpine_fjord import AlpineFjordScene
        return AlpineFjordScene(ctx, grid_n=grid_n, world_size=3400.0)
    if wonder == "lofoten":
        from lofoten import LofotenScene
        return LofotenScene(ctx, grid_n=grid_n, world_size=3400.0)
    raise ValueError(f"Unknown wonder: {wonder}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wonder", required=True, choices=["canyon", "zhangjiajie", "alpine", "lofoten"])
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--dur", type=float, default=9.0)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--shutter", type=float, default=0.45)
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(args.dur * args.fps))

    ctx = create_context(require=450)
    scene = build_scene(ctx, args.wonder, grid_n=4096)
    lens = CinemaLens(ctx, args.width, args.height)

    # Stream raw GL framebuffer RGB24 straight into libx264 with vflip (zero CPU flip copy, zero intermediate PNG I/O!)
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}",
        "-r", str(args.fps),
        "-i", "-",
        "-vf", "vflip",
        "-c:v", "libx264",
        "-preset", args.preset,
        "-crf", str(args.crf),
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    t_start = time.perf_counter()
    dt_sum = 0.0
    luma_hist = []
    clip_max = 0.0

    for idx in range(n_frames):
        tf0 = time.perf_counter()
        t_sec = idx / float(args.fps)
        scene.render_frame(
            lens, t_sec, dur_sec=args.dur,
            samples=args.samples, shutter=args.shutter, frame_idx=idx,
        )
        raw = lens.out_fbo.read(components=3, alignment=1)
        proc.stdin.write(raw)
        dt = time.perf_counter() - tf0
        dt_sum += dt

        if idx % 30 == 0 or idx == n_frames - 1:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((args.height, args.width, 3))[::16, ::16].astype(np.float32) / 255.0
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            lm = float(luma.mean())
            cp = float((luma > 0.992).mean() * 100.0)
            luma_hist.append(round(lm, 4))
            clip_max = max(clip_max, cp)
            avg_s = dt_sum / (idx + 1)
            eta_m = avg_s * (n_frames - idx - 1) / 60.0
            print(
                f"[{args.wonder.upper()}] frame {idx+1:4d}/{n_frames} ({(idx+1)/n_frames*100:5.1f}%) | "
                f"{dt:.2f}s (avg {avg_s:.2f}s) | ETA {eta_m:.1f}m | L={lm:.3f} clip={cp:.2f}%",
                flush=True,
            )

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        print(f"[ERROR] ffmpeg failed ({rc}):\n{err[-1500:]}", file=sys.stderr)
        sys.exit(rc)

    total_s = time.perf_counter() - t_start
    mb = out_path.stat().st_size / (1024 * 1024)
    meta = {
        "wonder": args.wonder,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "frames": n_frames,
        "samples": args.samples,
        "crf": args.crf,
        "totalSec": round(total_s, 1),
        "avgSecPerFrame": round(total_s / n_frames, 3),
        "sizeMB": round(mb, 2),
        "lumaSamples": luma_hist,
        "maxWhiteClipPct": round(clip_max, 3),
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] {args.wonder} -> {out_path} ({mb:.1f} MB) in {total_s/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
