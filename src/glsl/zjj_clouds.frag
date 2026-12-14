#include "math.glsl"

// Wonder 2 v3: True Sunlit Golden-Cream Billowing Mountain Sea-of-Clouds (Zhangjiajie 日出云海)!
// Uses true 3D altitude-aware pillar shadow marching along uSunDir (NOT ground-level uLight.r!) so open cloud
// billows glow with warm apricot-gold morning sunlight while towering pillars cast crisp diagonal shadows across the clouds!
in vec2 uv;
out vec4 frag;

layout(binding = 0) uniform sampler2D uTerrain;
layout(binding = 1) uniform sampler2D uLight;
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
uniform float uWorldSize;
uniform vec3 uSunDir;
uniform int uSampleIdx;
uniform float uZNear;
uniform float uZFar;

const vec3 SUN_COL = vec3(4.45, 2.50, 1.25);
const vec3 SKY_COL = vec3(0.24, 0.42, 0.72);

float depthToRayT(float d, vec3 rd) {
    if (d >= 0.99998) return 10500.0;
    float zNdc = d * 2.0 - 1.0;
    float zEye = (2.0 * uZNear * uZFar) / max(1e-5, (uZFar + uZNear) - zNdc * (uZFar - uZNear));
    return zEye / max(0.05, dot(rd, uCamFwd));
}

// Fast 5-tap altitude-aware pillar occlusion check directly at cloud point p along uSunDir!
float cloudPillarSunVis(vec3 p) {
    float vis = 1.0;
    const float dists[5] = float[5](35.0, 95.0, 185.0, 320.0, 520.0);
    for (int k = 0; k < 5; k++) {
        vec3 sp = p + uSunDir * dists[k];
        if (sp.y > 430.0) break;
        vec2 suv = sp.xz / uWorldSize + 0.5;
        if (suv.x > 0.015 && suv.x < 0.985 && suv.y > 0.015 && suv.y < 0.985) {
            float h = textureLod(uTerrain, suv, 0.0).r;
            vis *= smoothstep(-14.0, 20.0, sp.y - h);
            if (vis < 0.04) return 0.04;
        }
    }
    return vis;
}

// Sculpted billowing cauliflower stratus-cumulus cloud sea (y in [95, 250m])
float cloudSeaDensity(vec3 p) {
    vec2 flow = p.xz * 0.0026 + vec2(uTime * 0.014, uTime * 0.006);
    vec2 warp = vec2(fbm2(flow * 1.5, 3, 0.52), fbm2(flow * 1.5 + vec2(5.2, -3.7), 3, 0.52)) - 0.5;
    float billow2D = fbm2(flow + warp * 0.75, 5, 0.56);
    float puff2D   = ridged2(flow * 2.4 + warp * 0.55 + vec2(-2.1, 4.8), 4, 0.54);

    // Sculpted rolling cloud tops (145m in shadowed valleys -> 240m on sunlit cauliflower cloud crests!)
    float topY = 142.0 + billow2D * 66.0 + puff2D * 30.0;
    if (p.y > topY + 12.0 || p.y < 92.0) return 0.0;

    float vProf = smoothstep(topY + 10.0, topY - 14.0, p.y) * smoothstep(92.0, 128.0, p.y);
    if (vProf <= 0.001) return 0.0;

    // Multi-scale crisp cumulus-puff 3D structure (creates unmistakable sunlit cloud billows & crisp creases!)
    vec3 np = p * vec3(0.0125, 0.028, 0.0125) + vec3(uTime * 0.025, 0.0, uTime * 0.012);
    float b1 = fbm3(np, 4);
    float b2 = fbm3(np * 2.8 + vec3(4.1, 1.7, -2.3), 3);
    float shape = b1 * 0.60 + b2 * 0.40;
    float dens = smoothstep(0.30, 0.66, shape) * vProf;

    // Soft wisps clinging around sandstone pillar bases
    vec2 tuv = p.xz / uWorldSize + 0.5;
    if (tuv.x > 0.02 && tuv.x < 0.98 && tuv.y > 0.02 && tuv.y < 0.98) {
        float hTerr = textureLod(uTerrain, tuv, 0.0).r;
        float wallWrap = smoothstep(-6.0, 20.0, p.y - hTerr);
        dens *= mix(0.38, 1.0, wallWrap);
    }

    return dens * 0.046;
}

void main() {
    vec2 pNdc = (uv + uSubpixel / uRes) * 2.0 - 1.0;
    vec3 rd = normalize(
        uCamFwd
        + uCamRight * (pNdc.x * uTanHalfFov * uAspect)
        + uCamUp    * (pNdc.y * uTanHalfFov)
    );

    float depthVal = textureLod(uDepthTex, uv, 0.0).r;
    float maxT = min(depthToRayT(depthVal, rd), 9200.0);

    float yMin = 92.0, yMax = 252.0;
    float t0 = 0.0, t1 = maxT;
    if (abs(rd.y) < 1e-4) {
        if (uCamPos.y < yMin || uCamPos.y > yMax) { frag = vec4(0.0, 0.0, 0.0, 1.0); return; }
    } else {
        float ta = (yMin - uCamPos.y) / rd.y;
        float tb = (yMax - uCamPos.y) / rd.y;
        t0 = max(1.0, min(ta, tb));
        t1 = min(maxT, max(ta, tb));
    }
    if (t1 <= t0) {
        frag = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    t1 = min(t1, t0 + 4200.0);
    const int STEPS = 56;
    float dt = (t1 - t0) / float(STEPS);
    float jit = hash2i(ivec2(gl_FragCoord.xy) + ivec2(uSampleIdx * 41, uSampleIdx * 83));
    float t = t0 + dt * jit;

    float cosTheta = dot(rd, uSunDir);
    float g = 0.64;
    float phaseSun = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5));
    float phaseIso = 0.25 / PI;
    float phase = mix(phaseIso, phaseSun, 0.62);

    vec3 accum = vec3(0.0);
    float trans = 1.0;

    for (int i = 0; i < STEPS; i++) {
        vec3 p = uCamPos + rd * t;
        float d = cloudSeaDensity(p);
        if (d > 0.00025) {
            // Self-shadowing inside cumulus billows + TRUE altitude-aware pillar shadows cast across the clouds!
            float occSun = cloudSeaDensity(p + uSunDir * 14.0) * 20.0
                         + cloudSeaDensity(p + uSunDir * 44.0) * 48.0;
            float pillarVis = cloudPillarSunVis(p);
            // Multi-scattering approximation (Beer-Powder): warm bright sunlit tops, deep cool shadowed troughs!
            float beer = exp(-occSun * 2.2) * 0.65 + exp(-occSun * 0.55) * 0.35;
            float sunVis = beer * mix(0.18, 1.0, pillarVis);
            float topVis = exp(-cloudSeaDensity(p + vec3(0.0, 20.0, 0.0)) * 46.0);
            float powder = 1.0 - 0.45 * exp(-d * 52.0);

            // Radiant golden-cream sunlit cloud crests contrasting against serene slate-blue mountain cloud shadows!
            vec3 sunLit = SUN_COL * sunVis * (0.48 + 2.40 * phase) * powder;
            vec3 skyLit = SKY_COL * (0.30 + 0.80 * topVis) * vec3(0.84, 0.90, 1.05);
            vec3 scatter = (sunLit + skyLit) * vec3(1.00, 0.96, 0.92);

            // Smooth atmospheric integration toward misty golden sunrise horizon
            float distFade = exp(-t * 0.00016);
            vec3 farTint = mix(vec3(0.54, 0.62, 0.74), vec3(1.45, 0.94, 0.56), pow(max(0.0, cosTheta), 2.0));
            scatter = mix(farTint, scatter, distFade);

            float ext = 1.0 - exp(-d * dt * 1.85);
            accum += trans * scatter * ext;
            trans *= (1.0 - ext);
            if (trans < 0.012) break;
        }
        t += dt;
    }

    frag = vec4(accum, trans);
}
