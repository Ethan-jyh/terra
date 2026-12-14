#include "math.glsl"

// Wonder 3 v3: Ragged Cauliflower Sunlit Alpine Cumulus Wisps (ZERO smooth oval pancakes!)
// Uses heavy domain-warped 3D cumulus turbulence + multi-puff cauliflower clusters with cool shadowed undersides!
in vec2 uv;
out vec4 frag;

layout(binding = 2) uniform sampler2D uDepthTex;

uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;
uniform vec2 uSubpixel;
uniform vec2 uRes;
uniform float uTime;
uniform vec3 uSunDir;
uniform int uSampleIdx;
uniform float uZNear;
uniform float uZFar;

const vec3 SUN_COL = vec3(4.25, 3.62, 2.80);
const vec3 SKY_COL = vec3(0.28, 0.52, 0.94);

float depthToRayT(float d, vec3 rd) {
    if (d >= 0.99998) return 22000.0;
    float zNdc = d * 2.0 - 1.0;
    float zEye = (2.0 * uZNear * uZFar) / max(1e-5, (uZFar + uZNear) - zNdc * (uZFar - uZNear));
    return zEye / max(0.05, dot(rd, uCamFwd));
}

// Sculpted irregular cauliflower cumulus puff (heavy 3D domain warp breaks ANY smooth oval edge completely!)
float alpineCloudDensity(vec3 p) {
    if (p.y < 245.0 || p.y > 495.0) return 0.0;

    // Keep hero peak & glacial lake crystal-clear while letting scattered ragged fair-weather cumulus drift across distant valleys!
    float clearHero = smoothstep(780.0, 1480.0, length(p.xz - vec2(140.0, -40.0)));
    float clearCam  = smoothstep(680.0, 1320.0, length(p.xz - uCamPos.xz));
    float mask = clearHero * clearCam;
    if (mask <= 0.005) return 0.0;

    // Large-scale ragged drifting cloud streets warped by turbulent wind eddies
    vec2 cp = p.xz * 0.00056 + vec2(uTime * 0.007, -uTime * 0.003);
    vec2 cw = vec2(fbm2(cp * 1.9, 3, 0.52), fbm2(cp * 1.9 + vec2(5.4, -3.8), 3, 0.52)) - 0.5;
    float cov = fbm2(cp + cw * 0.85, 5, 0.56);
    float breakup = fbm2(cp * 3.4 - cw * 0.65 + vec2(-2.1, 4.7), 4, 0.55);
    float macro = cov * 0.72 + breakup * 0.28;
    float covEnv = smoothstep(0.52, 0.74, macro);
    if (covEnv <= 0.002) return 0.0;

    // Asymmetric flat cumulus base + billowing cauliflower tops tapering smoothly to zero at cloud edges!
    float hBase = 265.0 + (breakup - 0.5) * 32.0;
    float hTop  = hBase + 25.0 + covEnv * 165.0;
    float vProf = smoothstep(hBase - 14.0, hBase + 26.0, p.y) * smoothstep(hTop + 18.0, hTop - 52.0, p.y);
    if (vProf <= 0.002) return 0.0;

    // Crisp multi-scale 3D cumulus billowing turbulence
    vec3 np = p * vec3(0.0075, 0.011, 0.0075) + vec3(uTime * 0.018, 0.0, -uTime * 0.009);
    float b1 = fbm3(np, 4);
    float b2 = fbm3(np * 2.6 + vec3(3.1, -2.4, 5.7), 3);
    float puff = b1 * 0.62 + b2 * 0.38;

    float dens = smoothstep(0.32, 0.72, puff * 0.75 + covEnv * 0.45) * covEnv * vProf * mask;
    return dens * 0.034;
}

void main() {
    vec2 pNdc = (uv + uSubpixel / uRes) * 2.0 - 1.0;
    vec3 rd = normalize(
        uCamFwd
        + uCamRight * (pNdc.x * uTanHalfFov * uAspect)
        + uCamUp    * (pNdc.y * uTanHalfFov)
    );

    float depthVal = textureLod(uDepthTex, uv, 0.0).r;
    float maxT = min(depthToRayT(depthVal, rd), 13000.0);

    float yMin = 245.0, yMax = 495.0;
    float t0 = 0.0, t1 = maxT;
    if (abs(rd.y) < 1e-4) {
        if (uCamPos.y < yMin || uCamPos.y > yMax) { frag = vec4(0.0, 0.0, 0.0, 1.0); return; }
    } else {
        float ta = (yMin - uCamPos.y) / rd.y;
        float tb = (yMax - uCamPos.y) / rd.y;
        t0 = max(200.0, min(ta, tb));
        t1 = min(maxT, max(ta, tb));
    }
    if (t1 <= t0) {
        frag = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float marchSpan = min(t1 - t0, 4200.0);
    t1 = t0 + marchSpan;
    const int STEPS = 84;
    float dt = (t1 - t0) / float(STEPS);
    float jit = hash2i(ivec2(gl_FragCoord.xy) + ivec2(uSampleIdx * 53, uSampleIdx * 97));
    float t = t0 + dt * jit;

    float cosTheta = dot(rd, uSunDir);
    float g = 0.58;
    float phaseSun = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5));
    float phase = mix(0.25 / PI, phaseSun, 0.56);

    vec3 accum = vec3(0.0);
    float trans = 1.0;

    for (int i = 0; i < STEPS; i++) {
        vec3 p = uCamPos + rd * t;
        // Smooth radial & ray-span envelope so clouds NEVER clip sharply against ray-march boundaries!
        float spanFade = smoothstep(4200.0, 2600.0, t - t0);
        float d = alpineCloudDensity(p) * spanFade;
        if (d > 0.00016) {
            float occ = alpineCloudDensity(p + uSunDir * 24.0) * 34.0
                      + alpineCloudDensity(p + uSunDir * 72.0) * 86.0;
            float beer = exp(-occ * 2.4) * 0.64 + exp(-occ * 0.58) * 0.36;
            float topVis = exp(-alpineCloudDensity(p + vec3(0.0, 36.0, 0.0)) * 68.0);
            float powder = 1.0 - 0.42 * exp(-d * 65.0);

            // Crisp bright white sunlit tops contrasting with cool slate-blue shadowed cumulus bellies!
            vec3 sunLit = SUN_COL * beer * (0.40 + 1.85 * phase) * powder;
            vec3 skyLit = SKY_COL * (0.24 + 0.72 * topVis) * vec3(0.80, 0.86, 1.02);
            vec3 scatter = (sunLit + skyLit) * vec3(0.98, 0.98, 1.00);

            float distFade = exp(-t * 0.00009);
            scatter = mix(vec3(0.74, 0.82, 0.92), scatter, distFade);

            float ext = 1.0 - exp(-d * dt * 1.75);
            accum += trans * scatter * ext;
            trans *= (1.0 - ext);
            if (trans < 0.012) break;
        }
        t += dt;
    }

    frag = vec4(accum, trans);
}
