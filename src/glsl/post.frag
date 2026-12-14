#include "math.glsl"

in vec2 uv;
out vec4 frag;

uniform sampler2D sourceImg, blurA, blurB, blurC, blurD, blurE, blurF, blurG;
uniform float exposure;
uniform float bloomStrength;
uniform int frameIndex;
uniform float vignette;
uniform vec3 gradeShadow;
uniform vec3 gradeHigh;
uniform float saturation;
uniform float grainAmt;

vec3 acesFilm(vec3 x) {
    x = max(vec3(0.0), x);
    const float a = 2.51, b = 0.038, c = 2.43, d = 0.60, e = 0.15;
    return sat((x * (a * x + b)) / (x * (c * x + d) + e));
}

vec3 opticalBloom(vec2 p) {
    return 0.10 * texture(blurA, p).rgb
         + 0.12 * texture(blurB, p).rgb
         + 0.14 * texture(blurC, p).rgb
         + 0.16 * texture(blurD, p).rgb
         + 0.17 * texture(blurE, p).rgb
         + 0.15 * texture(blurF, p).rgb
         + 0.16 * texture(blurG, p).rgb;
}

void main() {
    // Subtle real-lens barrel distortion
    vec2 q = uv - 0.5;
    float r2 = dot(q, q);
    vec2 p = q * (0.992 + 0.016 * r2) + 0.5;

    vec3 col = max(vec3(0.0), texture(sourceImg, p).rgb);
    vec2 px = 1.0 / vec2(textureSize(sourceImg, 0));

    // Gentle optical micro-contrast (anti-softening without halo artifacts)
    vec3 soft = 0.25 * (
        texture(sourceImg, p + px).rgb +
        texture(sourceImg, p - px).rgb +
        texture(sourceImg, p + px * vec2(1.0, -1.0)).rgb +
        texture(sourceImg, p + px * vec2(-1.0, 1.0)).rgb
    );
    col += clamp(col - soft, -col * 0.55, vec3(0.45)) * 0.14;

    // 7-level optical lens halation
    col += opticalBloom(p) * bloomStrength * vec3(1.04, 0.96, 0.88);

    // Exposure + natural lens vignetting
    col *= exposure * (1.0 - r2 * vignette);

    // Filmic highlight roll-off (desaturate extreme incandescent cores smoothly into warm white-gold)
    float lum = luma(col);
    col = mix(col, vec3(lum), 0.03 + 0.16 * fb(1.5, 5.5, lum));
    col = acesFilm(col);

    // True sRGB-like photographic transfer curve
    col = pow(col, vec3(1.0 / 2.18));

    // Subtle photographic print toning (cool deep shadows, warm highlights)
    col += gradeShadow * (1.0 - col) * (1.0 - col);
    col += gradeHigh * fb(0.45, 0.92, luma(col));
    col = mix(vec3(luma(col)), col, saturation);

    // Fine 35mm film grain (uncorrelated temporal + spatial)
    ivec2 ip = ivec2(gl_FragCoord.xy);
    float g = hash2i(ip + ivec2(1241, 173) * frameIndex)
            + hash2i(ip + ivec2(77, 1612) * (frameIndex + 1)) - 1.0;
    col += g * grainAmt * (0.65 + 0.65 * sat(luma(col)));

    frag = vec4(sat(col), 1.0);
}
