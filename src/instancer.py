"""Pure-code procedural 3D mesh builders & GPU hardware instancer (shrubs, pines, boulders) for TERRA."""
import math
import numpy as np
import moderngl

from engine import load_shader, set_uniforms


def _icosphere(subdiv=1):
    """Build unit icosphere (verts, faces) purely in math."""
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1,  t,  0], [ 1,  t,  0], [-1, -t,  0], [ 1, -t,  0],
        [ 0, -1,  t], [ 0,  1,  t], [ 0, -1, -t], [ 0,  1, -t],
        [ t,  0, -1], [ t,  0,  1], [-t,  0, -1], [-t,  0,  1],
    ], dtype=np.float32)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
        (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
        (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
        (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1),
    ]
    v_list = verts.tolist()
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []
        def midpoint(a, b):
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            va, vb = v_list[a], v_list[b]
            m = [0.5*(va[0]+vb[0]), 0.5*(va[1]+vb[1]), 0.5*(va[2]+vb[2])]
            ln = math.sqrt(m[0]*m[0] + m[1]*m[1] + m[2]*m[2])
            idx = len(v_list)
            v_list.append([m[0]/ln, m[1]/ln, m[2]/ln])
            mid_cache[key] = idx
            return idx
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces.extend([(a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca)])
        faces = new_faces
    return np.asarray(v_list, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _pack_mesh(tri_pos, tri_norm, tri_col):
    """Interleave (N*3, 9) float32 vertex buffer: pos(3), norm(3), col(3)."""
    return np.concatenate([tri_pos, tri_norm, tri_col], axis=-1).astype(np.float32)


def build_desert_shrub_mesh(seed=101):
    """Build organic gnarled 3D juniper/sagebrush shrub mesh (multi-lobed canopy tufts + woody base)."""
    rng = np.random.default_rng(seed)
    bv, bf = _icosphere(subdiv=1)  # 80 tris per tuft

    pos_parts, norm_parts, col_parts = [], [], []
    # 7 organic overlapping asymmetric foliage lobes forming realistic natural desert juniper / tamarisk silhouette
    lobes = [
        (0.00, 0.72, 0.00, 0.62, 0.48, 0.58),
        (0.42, 0.58, 0.24, 0.46, 0.38, 0.44),
        (-0.38, 0.62, 0.28, 0.48, 0.40, 0.42),
        (0.18, 0.54, -0.42, 0.45, 0.36, 0.46),
        (-0.34, 0.48, -0.30, 0.42, 0.35, 0.42),
        (0.05, 1.02, 0.08, 0.38, 0.32, 0.36),
        (-0.14, 0.34, 0.06, 0.34, 0.26, 0.34),
    ]
    for cx, cy, cz, rx, ry, rz in lobes:
        v = bv.copy()
        # Organic bumpy foliage cluster silhouette
        bump = 1.0 + 0.24 * np.sin(v[:, 0]*5.1 + cx*7.0) * np.cos(v[:, 2]*4.7 + cz*5.0) + rng.uniform(-0.10, 0.10, len(v))
        v[:, 0] = v[:, 0] * rx * bump + cx
        v[:, 1] = v[:, 1] * ry * bump + cy
        v[:, 2] = v[:, 2] * rz * bump + cz
        # Flat-faceted triangles give crisp sunlit foliage sparkle at 4K (guarantee outward normal!)
        p0, p1, p2 = v[bf[:, 0]], v[bf[:, 1]], v[bf[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fn /= (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-8)
        centers = (p0 + p1 + p2) / 3.0
        lobe_out = centers - np.array([cx, cy, cz], dtype=np.float32)
        flip = np.sum(fn * lobe_out, axis=1) < 0.0
        fn[flip] = -fn[flip]
        out_n = centers - np.array([0.0, 0.45, 0.0], dtype=np.float32)
        out_n /= (np.linalg.norm(out_n, axis=1, keepdims=True) + 1e-8)
        vn = 0.55 * out_n + 0.45 * fn
        vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8)

        ao = np.clip(0.35 + 0.65 * (centers[:, 1] / 1.35) * (0.5 + 0.5 * np.linalg.norm(centers[:, [0, 2]], axis=1) / 0.95), 0.25, 1.0)
        hf = np.clip(centers[:, 1] / 1.35, 0.0, 1.0)
        c = np.stack([ao, np.ones_like(ao), hf], axis=-1)

        pos_parts.append(np.stack([p0, p1, p2], axis=1).reshape(-1, 3))
        norm_parts.append(np.repeat(vn, 3, axis=0))
        col_parts.append(np.repeat(c, 3, axis=0))

    return _pack_mesh(np.concatenate(pos_parts), np.concatenate(norm_parts), np.concatenate(col_parts))


def build_sandstone_boulder_mesh(seed=202):
    """Build high-detail angular fractured red-sandstone boulder mesh (subdiv=2 -> 320 jagged rock facets)."""
    rng = np.random.default_rng(seed)
    bv, bf = _icosphere(subdiv=2)
    v = bv.copy()
    # Apply 7 geological planar cleavages + organic rough sandstone surface crags!
    for _ in range(7):
        plane_n = rng.standard_normal(3).astype(np.float32)
        plane_n /= (np.linalg.norm(plane_n) + 1e-8)
        cut = float(rng.uniform(0.56, 0.84))
        proj = v @ plane_n
        mask = proj > cut
        v[mask] -= (proj[mask] - cut)[:, None] * plane_n[None, :] * 0.82
    crag = (
        0.08 * np.sin(v[:, 0] * 7.3 + v[:, 1] * 5.1) * np.cos(v[:, 2] * 6.7)
        + 0.04 * np.cos(v[:, 0] * 14.1 - v[:, 2] * 11.3)
        + rng.uniform(-0.025, 0.025, len(v))
    ).astype(np.float32)
    v *= (1.0 + crag[:, None])
    v[:, 0] *= 1.28
    v[:, 1] = v[:, 1] * 0.68 + 0.30
    v[:, 2] *= 1.10

    p0, p1, p2 = v[bf[:, 0]], v[bf[:, 1]], v[bf[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn /= (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-8)
    centers = (p0 + p1 + p2) / 3.0
    b_out = centers - np.array([0.0, 0.30, 0.0], dtype=np.float32)
    flip = np.sum(fn * b_out, axis=1) < 0.0
    fn[flip] = -fn[flip]
    ao = np.clip(0.32 + 0.68 * (centers[:, 1] / 0.95), 0.22, 1.0)
    c = np.stack([ao, np.zeros_like(ao), np.clip(centers[:, 1], 0.0, 1.0)], axis=-1)
    return _pack_mesh(
        np.stack([p0, p1, p2], axis=1).reshape(-1, 3),
        np.repeat(fn, 3, axis=0),
        np.repeat(c, 3, axis=0),
    )


def _add_trunk_prism(pos_parts, norm_parts, col_parts, r_bot, r_top, height, lean_x=0.0, lean_z=0.0, segs=5):
    """Add a tapered woody trunk prism (bark flag g=0) to mesh part lists."""
    angs = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    for k in range(segs):
        a0, a1 = float(angs[k]), float(angs[(k + 1) % segs])
        b0 = np.array([math.cos(a0) * r_bot, 0.0, math.sin(a0) * r_bot], dtype=np.float32)
        b1 = np.array([math.cos(a1) * r_bot, 0.0, math.sin(a1) * r_bot], dtype=np.float32)
        t0 = np.array([lean_x + math.cos(a0) * r_top, height, lean_z + math.sin(a0) * r_top], dtype=np.float32)
        t1 = np.array([lean_x + math.cos(a1) * r_top, height, lean_z + math.sin(a1) * r_top], dtype=np.float32)
        tris = np.array([[b0, b1, t1], [b0, t1, t0]], dtype=np.float32)
        n = np.array([math.cos(0.5 * (a0 + a1)), 0.12, math.sin(0.5 * (a0 + a1))], dtype=np.float32)
        n /= (np.linalg.norm(n) + 1e-8)
        pos_parts.append(tris.reshape(-1, 3))
        norm_parts.append(np.tile(n, (6, 1)))
        col_parts.append(np.tile(np.array([0.45, 0.0, 0.25], dtype=np.float32), (6, 1)))


def build_cliff_pine_mesh(seed=303):
    """Build iconic Zhangjiajie / Huangshan flat-crowned spreading mountain pine (trunk + 5 tiered umbrella foliage pads)."""
    rng = np.random.default_rng(seed)
    bv, bf = _icosphere(subdiv=1)
    pos_parts, norm_parts, col_parts = [], [], []

    # Sturdy slightly gnarled dark pine trunk
    _add_trunk_prism(pos_parts, norm_parts, col_parts, 0.13, 0.06, 1.35, lean_x=0.08, lean_z=-0.04, segs=5)

    # 5 asymmetric flattened umbrella pine needle pads (classic Chinese mountain pine silhouette!)
    pads = [
        ( 0.06, 1.52, -0.02, 0.88, 0.28, 0.82),  # main upper umbrella crown
        ( 0.56, 1.24,  0.22, 0.64, 0.22, 0.58),  # sweeping side bough
        (-0.52, 1.16,  0.28, 0.62, 0.22, 0.56),  # opposite terraced bough
        ( 0.18, 1.04, -0.52, 0.58, 0.21, 0.55),  # back spreading bough
        (-0.22, 0.86, -0.18, 0.50, 0.19, 0.48),  # lower shade tier
    ]
    for cx, cy, cz, rx, ry, rz in pads:
        v = bv.copy()
        # Flatten undersides slightly and roughen needle-pad rims organically
        v[:, 1] = np.where(v[:, 1] < 0.0, v[:, 1] * 0.55, v[:, 1] * 1.15)
        bump = 1.0 + 0.22 * np.sin(v[:, 0] * 5.7 + cx * 6.0) * np.cos(v[:, 2] * 5.3 + cz * 5.0) + rng.uniform(-0.08, 0.08, len(v))
        v[:, 0] = v[:, 0] * rx * bump + cx
        v[:, 1] = v[:, 1] * ry * bump + cy
        v[:, 2] = v[:, 2] * rz * bump + cz

        p0, p1, p2 = v[bf[:, 0]], v[bf[:, 1]], v[bf[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fn /= (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-8)
        centers = (p0 + p1 + p2) / 3.0
        lobe_out = centers - np.array([cx, cy, cz], dtype=np.float32)
        flip = np.sum(fn * lobe_out, axis=1) < 0.0
        fn[flip] = -fn[flip]
        out_n = centers - np.array([0.0, 0.85, 0.0], dtype=np.float32)
        out_n /= (np.linalg.norm(out_n, axis=1, keepdims=True) + 1e-8)
        vn = 0.58 * out_n + 0.42 * fn
        vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8)

        ao = np.clip(0.28 + 0.72 * (centers[:, 1] / 1.85), 0.22, 1.0)
        hf = np.clip((centers[:, 1] - 0.55) / 1.30, 0.0, 1.0)
        c = np.stack([ao, np.ones_like(ao), hf], axis=-1)

        pos_parts.append(np.stack([p0, p1, p2], axis=1).reshape(-1, 3))
        norm_parts.append(np.repeat(vn, 3, axis=0))
        col_parts.append(np.repeat(c, 3, axis=0))

    return _pack_mesh(np.concatenate(pos_parts), np.concatenate(norm_parts), np.concatenate(col_parts))


def build_conifer_tree_mesh(seed=404):
    """Build crisp multi-tiered Alpine / Fjord spruce conifer tree (5 ruffled drooping bough tiers + trunk)."""
    rng = np.random.default_rng(seed)
    pos_parts, norm_parts, col_parts = [], [], []

    _add_trunk_prism(pos_parts, norm_parts, col_parts, 0.11, 0.03, 2.20, segs=5)

    # 5 stacked irregular ruffled spruce bough whorls tapering naturally to a crisp spire tip!
    tiers = [
        (0.42, 0.96, 0.78),
        (0.92, 0.78, 0.72),
        (1.38, 0.60, 0.64),
        (1.80, 0.42, 0.56),
        (2.16, 0.24, 0.46),
    ]
    segs = 10
    for tidx, (y_base, rad, h_tier) in enumerate(tiers):
        angs = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False) + tidx * 0.42
        apex = np.array([rng.uniform(-0.04, 0.04), y_base + h_tier, rng.uniform(-0.04, 0.04)], dtype=np.float32)
        ring = []
        for k in range(segs):
            a = float(angs[k])
            # Alternating longer & shorter drooping branch tips for natural jagged conifer silhouette!
            r_j = rad * (1.14 if (k % 2 == 0) else 0.78) * float(rng.uniform(0.88, 1.12))
            y_j = y_base + float(rng.uniform(-0.08, 0.06))
            ring.append(np.array([math.cos(a) * r_j, y_j, math.sin(a) * r_j], dtype=np.float32))
        for k in range(segs):
            p0 = ring[k]
            p1 = ring[(k + 1) % segs]
            p2 = apex
            fn = np.cross(p1 - p0, p2 - p0)
            fn /= (np.linalg.norm(fn) + 1e-8)
            cen = (p0 + p1 + p2) / 3.0
            if np.dot(fn, cen - np.array([0.0, y_base, 0.0], dtype=np.float32)) < 0.0:
                fn = -fn
            ao = float(np.clip(0.24 + 0.76 * (cen[1] / 2.65), 0.20, 1.0))
            hf = float(np.clip(cen[1] / 2.65, 0.0, 1.0))
            pos_parts.append(np.array([p0, p1, p2], dtype=np.float32))
            norm_parts.append(np.tile(fn, (3, 1)))
            col_parts.append(np.tile(np.array([ao, 1.0, hf], dtype=np.float32), (3, 1)))

    return _pack_mesh(np.concatenate(pos_parts), np.concatenate(norm_parts), np.concatenate(col_parts))


class InstancedMeshPass:
    """Renders tens to hundreds of thousands of 3D procedural meshes directly into the raymarcher's depth buffer."""

    def __init__(self, ctx, mesh_vbo_data, instances_data):
        """
        mesh_vbo_data: (M, 9) float32 array [pos3, norm3, col3]
        instances_data: (K, 8) float32 array [x, y, z, scale, yaw, tilt, variant, subtype]
        """
        self.ctx = ctx
        self.n_verts = int(mesh_vbo_data.shape[0])
        self.n_inst = int(instances_data.shape[0])
        self.prog = ctx.program(
            vertex_shader=load_shader("instanced_mesh.vert"),
            fragment_shader=load_shader("instanced_mesh.frag"),
        )
        self.mesh_vbo = ctx.buffer(np.ascontiguousarray(mesh_vbo_data, dtype=np.float32).tobytes())
        self.inst_vbo = ctx.buffer(np.ascontiguousarray(instances_data, dtype=np.float32).tobytes())
        self.vao = ctx.vertex_array(
            self.prog,
            [
                (self.mesh_vbo, "3f 3f 3f", "inPos", "inNorm", "inCol"),
                (self.inst_vbo, "4f 4f /i", "iPosScale", "iRotTint"),
            ],
        )

    def render(self, light_tex, **uniforms):
        if self.n_inst <= 0:
            return
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        light_tex.use(1)
        set_uniforms(self.prog, uLight=1, **uniforms)
        self.vao.render(moderngl.TRIANGLES, vertices=self.n_verts, instances=self.n_inst)
        self.ctx.disable(moderngl.DEPTH_TEST)
