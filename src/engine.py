"""Core hardware OpenGL 4.5 EGL context bootstrap, shader #include resolver, and GPU helpers for TERRA."""
import glob
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GLSL_DIR = Path(__file__).resolve().parent / "glsl"
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "out"


def bootstrap_nvidia_egl():
    """Ensure Linux headless EGL picks hardware NVIDIA driver (not Mesa llvmpipe)."""
    if os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"):
        return
    candidates = [
        *sorted(glob.glob("/usr/lib64-nvidia/libEGL_nvidia.so*")),
        *sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so*")),
    ]
    if candidates:
        cfg = Path("/tmp/terra_10_nvidia_egl.json")
        cfg.write_text(
            json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": candidates[0]}}),
            encoding="utf-8",
        )
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(cfg)
        nv_dir = str(Path(candidates[0]).parent)
        ld = os.environ.get("LD_LIBRARY_PATH", "")
        if nv_dir not in ld:
            os.environ["LD_LIBRARY_PATH"] = f"{nv_dir}:{ld}" if ld else nv_dir


def create_context(require=450):
    bootstrap_nvidia_egl()
    import moderngl

    ctx = moderngl.create_standalone_context(require=require, backend="egl")
    vendor = ctx.info.get("GL_VENDOR", "")
    renderer = ctx.info.get("GL_RENDERER", "")
    version = ctx.info.get("GL_VERSION", "")
    print(f"[TERRA GPU] {vendor} | {renderer} | OpenGL {version}", flush=True)
    if "llvmpipe" in renderer.lower() or "swiftshader" in renderer.lower():
        raise RuntimeError(f"Refusing software OpenGL renderer: {renderer}")
    return ctx


def load_shader(filename, defines=""):
    """Load GLSL file from src/glsl/ with recursive #include resolution and #version 450 header."""
    seen = set()

    def _resolve(name):
        path = GLSL_DIR / name
        text = path.read_text(encoding="utf-8")

        def repl(m):
            inc = m.group(1)
            if inc in seen:
                return ""
            seen.add(inc)
            return _resolve(inc)

        return re.sub(r'^\s*#include\s+"([^"]+)"\s*$', repl, text, flags=re.M)

    body = _resolve(filename)
    header = "#version 450 core\n"
    if defines:
        header += defines.strip() + "\n"
    return header + body


def clamp_tex(tex, linear=True, mipmap=False):
    import moderngl

    tex.repeat_x = False
    tex.repeat_y = False
    if linear:
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR if mipmap else moderngl.LINEAR, moderngl.LINEAR)
    else:
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    return tex


def repeat_tex(tex, linear=True, mipmap=False):
    import moderngl

    tex.repeat_x = True
    tex.repeat_y = True
    if linear:
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR if mipmap else moderngl.LINEAR, moderngl.LINEAR)
    else:
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    return tex


def set_uniforms(prog, **kwargs):
    for k, v in kwargs.items():
        if k in prog:
            prog[k].value = v
