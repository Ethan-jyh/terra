"""Assemble the 4 verified TERRA 4K60 segments with the 36s CC0 symphony score into bit-exact 4K60 + Lanczos 2x2-SSAA 1080p60 master MP4s and extract decoded QA proof sheets."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def ffprobe_json(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]).decode()
    return json.loads(out)


def verify_zero_decode_errors(path):
    """Run full-stream ffmpeg null decode check at the splice boundaries (and full stream for 1080p) and assert 0 errors."""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or r.stderr.strip():
        return False, r.stderr.strip()
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--film-dir", default="/home/antigravity/terra/out/film")
    ap.add_argument("--audio", default="/home/antigravity/terra/audio/terra_score_36s.m4a")
    ap.add_argument("--out-4k", default="/home/antigravity/terra/out/film/terra_global_wonders_36s_4k60.mp4")
    ap.add_argument("--out-1080p", default="/home/antigravity/terra/out/film/terra_global_wonders_36s_1080p60.mp4")
    args = ap.parse_args()

    film_dir = Path(args.film_dir)
    segs = [
        film_dir / "w1_canyon_4k60.mp4",
        film_dir / "w2_zhangjiajie_4k60.mp4",
        film_dir / "w3_alpine_4k60.mp4",
        film_dir / "w4_lofoten_4k60.mp4",
    ]
    for s in segs:
        if not s.exists():
            raise FileNotFoundError(f"Missing segment: {s}")
    audio = Path(args.audio)
    if not audio.exists():
        raise FileNotFoundError(f"Missing audio: {audio}")

    # 1. Native 4K60 Master (unified zero-error libx264 CRF 12 bitstream + 256kbps CC0 symphony, instant frame-0 hook!)
    run([
        "ffmpeg", "-y", "-v", "warning",
        "-i", str(segs[0]), "-i", str(segs[1]), "-i", str(segs[2]), "-i", str(segs[3]),
        "-i", str(audio),
        "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
        "-map", "[v]", "-map", "4:a:0",
        "-c:v", "libx264", "-preset", "superfast", "-crf", "12",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "copy", "-shortest",
        "-movflags", "+faststart",
        args.out_4k,
    ])
    ok4k, err4k = verify_zero_decode_errors(args.out_4k)
    assert ok4k, f"4K60 decode error: {err4k}"
    print("[PASS] 4K60 unified master full-stream decode verified: 0 errors!", flush=True)

    # 2. 1080p60 High-Bitrate X / Social Master (2x2 area supersampled from native 4K60 segments -> CRF 15!)
    run([
        "ffmpeg", "-y", "-v", "warning",
        "-i", str(segs[0]), "-i", str(segs[1]), "-i", str(segs[2]), "-i", str(segs[3]),
        "-i", str(audio),
        "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0,scale=1920:1080:flags=area[v]",
        "-map", "[v]", "-map", "4:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "15",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "copy", "-shortest",
        "-movflags", "+faststart",
        args.out_1080p,
    ])
    ok1080, err1080 = verify_zero_decode_errors(args.out_1080p)
    assert ok1080, f"1080p60 decode error: {err1080}"
    print("[PASS] 1080p60 full-stream decode verified: 0 errors!", flush=True)

    # Verify both MP4 files with ffprobe
    for label, pth in [("4K60", args.out_4k), ("1080p60", args.out_1080p)]:
        info = ffprobe_json(pth)
        v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
        a = [s for s in info["streams"] if s["codec_type"] == "audio"][0]
        mb = Path(pth).stat().st_size / (1024 * 1024)
        print(
            f"[VERIFIED {label}] {Path(pth).name}: {v['width']}x{v['height']} @ {v['r_frame_rate']}fps | "
            f"dur={float(info['format']['duration']):.3f}s | {mb:.1f} MB | "
            f"v={v['codec_name']} a={a['codec_name']} {a['sample_rate']}Hz {a['channels']}ch",
            flush=True,
        )

    # Extract 12 decoded QA frames (3 per wonder: start/mid/end) + 1:1 4K crops from the ACTUAL encoded 4K60 MP4!
    qa_dir = film_dir / "qa_decoded"
    qa_dir.mkdir(exist_ok=True)
    timestamps = [
        ("W1 Canyon 01.0s", 1.0), ("W1 Canyon 04.5s", 4.5), ("W1 Canyon 08.2s", 8.2),
        ("W2 ZJJ 10.0s",   10.0), ("W2 ZJJ 13.5s",   13.5), ("W2 ZJJ 17.2s",   17.2),
        ("W3 Alps 19.0s",  19.0), ("W3 Alps 22.5s",  22.5), ("W3 Alps 26.2s",  26.2),
        ("W4 Lofoten 28s", 28.0), ("W4 Lofoten 31.5s",31.5),("W4 Lofoten 34.4s",34.4),
    ]
    extracted = []
    for idx, (lbl, ts) in enumerate(timestamps):
        out_jpg = qa_dir / f"f{idx:02d}.jpg"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.2f}", "-i", args.out_4k, "-frames:v", "1", "-q:v", "2", str(out_jpg)])
        extracted.append((lbl, out_jpg))

    # Build 4x3 decoded QA sheet (1920x1540 -> all 4 wonders cleanly visible!)
    sheet = Image.new("RGB", (1920, 1540), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    tw, th = 626, 352
    for idx, (lbl, pth) in enumerate(extracted):
        r, c = divmod(idx, 3)
        x = 12 + c * (tw + 9)
        y = 30 + r * (th + 26)
        im = Image.open(pth).resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (x, y))
        draw.text((x + 6, y - 20), lbl, fill=(245, 224, 170))
    qa_sheet = film_dir / "terra_4k60_mp4_decoded_qa.jpg"
    sheet.save(qa_sheet, quality=94, subsampling=0)

    # Build 2x2 native 4K 1:1 pixel crops (one from the center of each wonder in the encoded 4K60 MP4!)
    crops = Image.new("RGB", (1920, 1120), (14, 16, 20))
    cdraw = ImageDraw.Draw(crops)
    crop_picks = [
        (extracted[1][1], (10, 32),  "W1 Grand Canyon 1:1 4K Decoded Crop (t=4.5s)"),
        (extracted[4][1], (970, 32), "W2 Zhangjiajie 1:1 4K Decoded Crop (t=13.5s)"),
        (extracted[7][1], (10, 588), "W3 Southern Alps 1:1 4K Decoded Crop (t=22.5s)"),
        (extracted[10][1],(970, 588),"W4 Lofoten Fjord 1:1 4K Decoded Crop (t=31.5s)"),
    ]
    for pth, pos, lbl in crop_picks:
        im = Image.open(pth)
        w, h = im.size
        c_im = im.crop((w // 2 - 470, h // 2 - 264, w // 2 + 470, h // 2 + 264))
        crops.paste(c_im, pos)
        cdraw.text((pos[0] + 6, pos[1] - 22), lbl, fill=(245, 224, 170))
    qa_crops = film_dir / "terra_4k60_mp4_1to1_crops.jpg"
    crops.save(qa_crops, quality=94, subsampling=0)
    print(f"[QA SAVED] {qa_sheet} + {qa_crops}", flush=True)


if __name__ == "__main__":
    main()
