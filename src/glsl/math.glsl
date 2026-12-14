// Shared procedural math, multi-octave noise, hexagonal basalt cells, and physical blackbody radiation.

const float PI = 3.14159265359;

float sat(float x) { return clamp(x, 0.0, 1.0); }
vec2  sat(vec2 x)  { return clamp(x, 0.0, 1.0); }
vec3  sat(vec3 x)  { return clamp(x, 0.0, 1.0); }

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float fb(float a, float b, float x) {
    return smoothstep(a, b, x);
}

// Fast, artifact-free integer hash (PCG-style)
uint uhash(uint x) {
    x ^= x >> 17u;
    x *= 0xed5ad4bbu;
    x ^= x >> 11u;
    x *= 0xac4c1b51u;
    x ^= x >> 15u;
    x *= 0x31848babu;
    x ^= x >> 14u;
    return x;
}

float hash21(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p))) * uvec2(1597334677u, 3812015801u);
    uint n = (q.x ^ q.y) * 1597334677u;
    return float(n) * (1.0 / 4294967295.0);
}

float hash2i(ivec2 p) {
    uint n = uhash(uint(p.x) * 374761393u + uint(p.y) * 668265263u);
    return float(n) * (1.0 / 4294967295.0);
}

vec2 hash22(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p)));
    uint h1 = uhash(q.x * 1664525u + q.y * 1013904223u + 17u);
    uint h2 = uhash(q.x * 2246822519u + q.y * 3266489917u + 31u);
    return vec2(float(h1), float(h2)) * (1.0 / 4294967295.0);
}

float hash31(vec3 p) {
    uvec3 q = uvec3(ivec3(floor(p)));
    uint h = uhash(q.x * 374761393u ^ (q.y * 668265263u) ^ (q.z * 2147483647u));
    return float(h) * (1.0 / 4294967295.0);
}

// Smooth value noise + analytical derivatives
vec3 noised2(vec2 x) {
    vec2 i = floor(x);
    vec2 f = fract(x);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float a = hash21(i + vec2(0.0, 0.0));
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    return vec3(
        k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y,
        du * (vec2(k1, k2) + k3 * u.yx)
    );
}

float vnoise2(vec2 x) {
    vec2 i = floor(x);
    vec2 f = fract(x);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i + vec2(0.0, 0.0)), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float vnoise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0,0,0));
    float n100 = hash31(i + vec3(1,0,0));
    float n010 = hash31(i + vec3(0,1,0));
    float n110 = hash31(i + vec3(1,1,0));
    float n001 = hash31(i + vec3(0,0,1));
    float n101 = hash31(i + vec3(1,0,1));
    float n011 = hash31(i + vec3(0,1,1));
    float n111 = hash31(i + vec3(1,1,1));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

const mat2 M2 = mat2(0.80, -0.60, 0.60, 0.80);

float fbm2(vec2 p, int oct, float gain) {
    float v = 0.0, a = 0.5, norm = 0.0;
    for (int i = 0; i < oct; i++) {
        v += a * vnoise2(p);
        norm += a;
        p = M2 * p * 2.03 + vec2(13.7, 29.1);
        a *= gain;
    }
    return v / max(norm, 1e-5);
}

float ridged2(vec2 p, int oct, float gain) {
    float v = 0.0, a = 0.5, w = 1.0, norm = 0.0;
    for (int i = 0; i < oct; i++) {
        float n = 1.0 - abs(vnoise2(p) * 2.0 - 1.0);
        n = n * n * w;
        w = clamp(n * 1.85, 0.15, 1.0);
        v += a * n;
        norm += a;
        p = M2 * p * 2.07 + vec2(37.2, 17.9);
        a *= gain;
    }
    return v / max(norm, 1e-5);
}

float fbm3(vec3 p, int oct) {
    float v = 0.0, a = 0.5, norm = 0.0;
    for (int i = 0; i < oct; i++) {
        v += a * vnoise3(p);
        norm += a;
        p = p * 2.04 + vec3(17.3, 31.1, 11.7);
        a *= 0.5;
    }
    return v / max(norm, 1e-5);
}

// Irregular Voronoi hexagonal prism columns (authentic Icelandic basalt!)
// Returns vec3(edgeDist, cellId, cellHeightJitter)
vec3 basaltColumns(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float d1 = 8.0, d2 = 8.0;
    vec2 bestCell = vec2(0.0);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g) * 0.72 + 0.14;
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                bestCell = n + g;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float edge = sqrt(d2) - sqrt(d1);
    float id = hash21(bestCell);
    float h = hash21(bestCell + vec2(91.3, 47.1));
    return vec3(edge, id, h);
}

// Physically grounded Planck blackbody glow for molten basalt lava (650K -> 1420K)
vec3 blackbodyLava(float tempK) {
    // Normalize 700K..1420K
    float u = sat((tempK - 700.0) / 720.0);
    if (u <= 0.001) return vec3(0.0);
    // Physically motivated Stefan-Boltzmann radiance ramp (T^4 feel)
    float power = pow(u, 2.35) * 18.0;
    vec3 c1 = vec3(0.55, 0.015, 0.002);  // 750K dark cherry
    vec3 c2 = vec3(1.00, 0.14,  0.008);  // 980K molten red-orange
    vec3 c3 = vec3(1.00, 0.52,  0.065);  // 1180K bright magma gold-orange
    vec3 c4 = vec3(1.00, 0.88,  0.52);   // 1380K incandescent yellow-white core
    vec3 col = mix(c1, c2, sat(u * 3.0));
    col = mix(col, c3, sat((u - 0.33) * 2.5));
    col = mix(col, c4, sat((u - 0.72) * 3.6));
    return col * power;
}
