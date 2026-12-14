#include "math.glsl"

in vec2 uv;
out vec4 frag;

layout(binding = 0) uniform sampler2D uTerrain;  // R=h, G=crownMask, B=mossMask, A=chasmDepth
layout(binding = 1) uniform sampler2D uLight;    // R=sunShadow, G=skyAO, B=cloudBounce, A=valleyOpen
layout(binding = 5) uniform sampler3D uRockVol;  // 128^3 verified 3D fractured quartz-sandstone volume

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

const vec3 SUN_COL    = vec3(4.35, 2.38, 1.15);  // Blazing golden Hunan sunrise light raking across spires
const vec3 SKY_COL    = vec3(0.22, 0.42, 0.74);  // Deep crisp blue-jade mountain dawn sky fill
const vec3 BOUNCE_COL = vec3(1.35, 0.95, 0.68);  // Warm glowing cloud-sea upward diffuse scatter
const vec3 FOG_COOL   = vec3(0.32, 0.47, 0.66);  // Classic Chinese shanshui blue-teal mountain haze
const vec3 FOG_WARM   = vec3(1.85, 1.08, 0.56);  // Golden-apricot sunrise atmospheric glow

const mat3 CLEAVE1 = mat3( 0.98,  0.16,  0.00, -0.16,  0.98,  0.00,  0.00,  0.00,  1.00);
const mat3 CLEAVE2 = mat3( 0.95,  0.00, -0.31,  0.00,  1.00,  0.00,  0.31,  0.00,  0.95);
const mat3 CLEAVE3 = mat3( 0.80, -0.10,  0.59,  0.10,  0.99,  0.08, -0.59,  0.00,  0.80);

// ===================================================================== TERRAIN & ENDLESS MISTY SHANSHUI SPIRES (12KM!)
vec4 sampleTerrain(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uTerrain, clamp(tuv, 0.0003, 0.9997), 0.0);
}

vec4 sampleLight(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uLight, clamp(tuv, 0.0003, 0.9997), 0.0);
}

// Endless misty layers of natural distant Wulingyuan karst mountain ranges (ZERO flat Voronoi blocks!)
float farPeaksH(vec2 xz) {
    vec2 wp1 = xz * 0.00058 + (vec2(fbm2(xz * 0.00028, 3, 0.5), fbm2(xz * 0.00028 + 7.3, 3, 0.5)) - 0.5) * 0.75;
    float macroRange = ridged2(wp1, 5, 0.56);
    float midPeaks   = ridged2(xz * 0.0019 + vec2(3.1, -1.7), 4, 0.55);
    float karstNeedles = pow(ridged2(xz * 0.0046 + vec2(-5.2, 4.1), 3, 0.54), 1.8);
    float rangeEnv = fbm2(xz * 0.00032 + vec2(2.4, -6.1), 3, 0.52);
    float h = 65.0 + 335.0 * pow(macroRange, 1.35) * (0.55 + 0.65 * rangeEnv)
            + 95.0 * pow(midPeaks, 1.5)
            + 55.0 * karstNeedles * smoothstep(0.35, 0.85, macroRange);
    return h;
}

float evalTerrainHeight(vec2 xz, out vec4 tData) {
    float edgeDist = max(abs(xz.x), abs(xz.y));
    if (edgeDist < uWorldSize * 0.488) {
        tData = sampleTerrain(xz);
        float blend = smoothstep(uWorldSize * 0.415, uWorldSize * 0.488, edgeDist);
        if (blend > 0.0) {
            float fh = farPeaksH(xz);
            tData.r = mix(tData.r, fh, blend);
            tData.g = smoothstep(145.0, 240.0, tData.r);
        }
        return tData.r;
    } else {
        float fh = farPeaksH(xz);
        tData = vec4(fh, smoothstep(145.0, 240.0, fh), 0.75, smoothstep(185.0, 65.0, fh));
        return fh;
    }
}

vec3 calcTerrainNormal(vec2 xz, float dist) {
    float eps = clamp(0.36 + dist * 0.0006, 0.36, 4.2);
    vec4 d;
    float hL = evalTerrainHeight(xz - vec2(eps, 0.0), d);
    float hR = evalTerrainHeight(xz + vec2(eps, 0.0), d);
    float hD = evalTerrainHeight(xz - vec2(0.0, eps), d);
    float hU = evalTerrainHeight(xz + vec2(0.0, eps), d);
    return normalize(vec3(hL - hR, 2.0 * eps, hD - hU));
}

vec4 sampleRockVol(vec3 p, mat3 rot, vec3 scale) {
    vec3 uvw = (rot * p) / scale;
    float minS = min(min(scale.x, scale.y), scale.z);
    vec4 s = texture(uRockVol, uvw);
    vec3 g = transpose(rot) * (s.xyz / (scale / minS));
    return vec4(g, s.w);
}

// ===================================================================== GOLDEN HUNAN MORNING SUNRISE SKY
vec3 evalClearSky(vec3 rd) {
    float elev = max(0.0, rd.y);
    float s = max(0.0, dot(rd, uSunDir));

    vec3 zenith    = vec3(0.028, 0.095, 0.255);
    vec3 midSky    = vec3(0.165, 0.335, 0.585);
    vec3 horizCool = vec3(0.52, 0.64, 0.78);
    vec3 horizWarm = vec3(2.65, 1.38, 0.62);
    vec3 horiz = mix(horizCool, horizWarm, pow(s, 1.8) * 0.88 + 0.10);

    vec3 col = mix(horiz, midSky, 1.0 - exp(-elev * 6.0));
    col = mix(col, zenith, 1.0 - exp(-elev * 2.1));

    col += vec3(1.0, 0.70, 0.36) * (0.16 * pow(s, 5.5) + 0.62 * pow(s, 42.0) + 2.8 * pow(s, 360.0));
    col += vec3(28.0, 19.0, 10.5) * smoothstep(0.99972, 0.99993, s);
    return col;
}

vec3 evalSkyWithClouds(vec3 rd) {
    vec3 sky = evalClearSky(rd);
    if (rd.y <= 0.002) return sky;
    float s = max(0.0, dot(rd, uSunDir));

    vec2 pHi = rd.xz * (4600.0 / (rd.y + 0.075)) + vec2(uTime * 12.0, -uTime * 5.0);
    vec2 sUv = vec2(pHi.x * 0.00018, pHi.y * 0.00046);
    float c1 = fbm2(sUv + fbm2(sUv * 1.9, 3, 0.5) * 0.55, 5, 0.54);
    float cHi = smoothstep(0.44, 0.82, c1) * smoothstep(0.012, 0.14, rd.y) * (1.0 - smoothstep(0.48, 0.88, rd.y));
    vec3 hiCol = mix(vec3(0.84, 0.85, 0.92), vec3(2.65, 1.48, 0.76), pow(s, 1.4) * 0.78 + 0.22);
    sky = mix(sky, hiCol, cHi * 0.56);
    return sky;
}

// Crisp layered shanshui blue-to-gold mountain aerial perspective!
vec3 applyShanshuiMist(vec3 col, vec3 pos, vec3 rd, float dist) {
    float s = max(0.0, dot(rd, uSunDir));
    float avgY = max(0.0, 0.5 * (pos.y + uCamPos.y));
    float density = 0.00021 * exp(-avgY * 0.0028) + 0.000046;
    float fogAmt = 1.0 - exp(-dist * density);

    vec3 fogCol = mix(FOG_COOL, FOG_WARM, pow(s, 2.2) * 0.84);
    fogCol = mix(fogCol, evalClearSky(normalize(vec3(rd.x, max(0.015, rd.y), rd.z))), smoothstep(2000.0, 8200.0, dist) * 0.64);
    return mix(col, fogCol, sat(fogAmt));
}

// ===================================================================== SHADE DEVONIAN QUARTZ-SANDSTONE PILLARS
vec3 shadeZhangjiajieRock(vec3 p, vec3 rd, float dist, vec4 tData) {
    vec3 N = calcTerrainNormal(p.xz, dist);
    vec4 lData = sampleLight(p.xz);
    float edgeFade = 1.0 - smoothstep(uWorldSize * 0.415, uWorldSize * 0.488, max(abs(p.x), abs(p.z)));
    float sunVis      = mix(sat(dot(N, uSunDir) * 1.45), lData.r, edgeFade);
    float skyAO       = mix(0.74, lData.g, edgeFade);
    float cloudBounce = lData.b * edgeFade;

    float cliffMask = smoothstep(0.84, 0.26, N.y);

    // 1. VERIFIED 3D QUARTZ-SANDSTONE FRACTURE VOLUME (vertical tectonic shafts + crisp horizontal Devonian beds!)
    vec4 vMacro = sampleRockVol(p, CLEAVE1, vec3(95.0, 125.0, 95.0));
    vec4 vMid   = sampleRockVol(p + vec3(19.0, 41.0, 73.0), CLEAVE2, vec3(24.0, 32.0, 24.0));
    vec4 vFine  = sampleRockVol(p - vec3(11.0, 7.0, 19.0), CLEAVE3, vec3(7.2, 8.8, 7.2));

    float fMid   = 1.0 - smoothstep(850.0, 2900.0, dist);
    float fFine  = 1.0 - smoothstep(280.0, 1300.0, dist);
    float fMicro = 1.0 - smoothstep(120.0, 560.0, dist);

    vec3 rockSlope = vMacro.xyz * 0.36 + vMid.xyz * 0.48 * fMid + vFine.xyz * 0.42 * fFine;

    if (fFine > 0.01) {
        // Horizontal Devonian quartz-sandstone bedding cracks + vertical columnar fracture ribs!
        float yS = p.y + p.x * 0.012 - p.z * 0.008;
        float bedGrad = cos(yS * 1.15 + vMacro.w * 2.4) * 0.30 + cos(yS * 3.4 + vMid.w * 2.8) * 0.15;
        vec3 jnt = basaltColumns(p.xz * 0.16 + N.xz * 0.12);
        float vCrack = smoothstep(0.075, 0.010, jnt.x) * cliffMask;
        rockSlope += vec3((jnt.y - 0.5) * 0.36 * cliffMask, bedGrad * cliffMask, (jnt.z - 0.5) * 0.36 * cliffMask) * fFine;
        skyAO *= (1.0 - vCrack * 0.44 * fFine);
    }

    if (fMicro > 0.01) {
        vec3 g1 = noised2(p.xz * 1.7 + vec2(p.y * 1.2, -p.y * 0.8));
        vec3 g2 = noised2(p.xz * 5.2 - vec2(p.y * 3.4, p.y * 2.1));
        rockSlope += vec3(g1.y * 0.24 + g2.y * 0.10, (g1.x - 0.5) * 0.16, g1.z * 0.24 + g2.z * 0.10) * fMicro;
    }

    rockSlope -= N * dot(rockSlope, N);
    float slopeAmp = 0.48 + 0.52 * cliffMask;
    vec3 detailN = normalize(N + rockSlope * slopeAmp * inversesqrt(1.0 + 0.55 * dot(rockSlope, rockSlope)));

    float cavity = mix(0.46, 1.18, clamp(vMacro.w * 0.35 + vMid.w * 0.38 + vFine.w * 0.27, 0.0, 1.0));
    skyAO *= mix(1.0, cavity, 0.62);

    // 2. AUTHENTIC ZHANGJIAJIE QUARTZ-SANDSTONE PALETTE (Weathered Silver-Buff Quartz, Warm Ochre Seams, Dark Monsoon Water Streaks & Lush Emerald Moss!)
    float yS = p.y + p.x * 0.012 - p.z * 0.008;
    float strata = fbm2(vec2(yS * 0.085, 2.7), 4, 0.54);
    float rockVar = fbm2(p.xz * 0.032, 4, 0.54);

    vec3 quartzGrey  = vec3(0.24, 0.245, 0.248);  // Authentic weathered cool silver-grey Devonian quartz sandstone
    vec3 quartzBuff  = vec3(0.41, 0.355, 0.285);  // Sun-bleached pale sandstone strata
    vec3 ironOchre   = vec3(0.38, 0.235, 0.145);  // Warm iron-mineral quartz streaks (iconic Wulingyuan cliff warmth!)
    vec3 albedo = mix(quartzGrey, quartzBuff, sat(strata * 0.60 + rockVar * 0.40));
    albedo = mix(albedo, ironOchre, smoothstep(0.56, 0.84, strata) * 0.52);

    // Vertical dark humid monsoon rainwater streaks running down sheer pillar walls
    float streakU = p.x * 0.11 + p.z * 0.11 + fbm2(p.xz * 0.03, 2, 0.5) * 3.0;
    float wStreak = smoothstep(0.48, 0.78, fbm2(vec2(streakU, p.y * 0.006), 4, 0.56)) * cliffMask;
    albedo = mix(albedo, vec3(0.055, 0.062, 0.065), wStreak * 0.68);
    albedo *= cavity;

    // Lush subtropical emerald-jade moss, ferns & dense pine undergrowth covering every flat crown, horizontal ledge & valley floor!
    float mossMicro = fbm2(p.xz * 0.34, 4, 0.55);
    float topMoss   = smoothstep(0.36, 0.72, detailN.y) * (0.76 + 0.24 * tData.b);
    // Horizontal mossy crevices clinging halfway up sheer sandstone cliffs!
    float ledgeCrevice = smoothstep(0.24, 0.52, detailN.y) * smoothstep(0.48, 0.80, sin(yS * 0.36 + rockVar * 3.0) * 0.5 + 0.5) * 0.78;
    float vegMask   = clamp(max(topMoss, ledgeCrevice), 0.0, 1.0);
    vec3 lushGreen  = mix(vec3(0.022, 0.068, 0.026), vec3(0.075, 0.132, 0.036), mossMicro);
    albedo = mix(albedo, lushGreen, vegMask * 0.94);
    float rough = mix(0.76, 0.90, vegMask);

    // 3. PHYSICAL PBR LIGHTING (Warm Golden Sunrise + Cool Misty Sky + Luminous Cloud-Sea Bounce!)
    vec3 V = -rd;
    vec3 H = normalize(uSunDir + V);
    float ndl = max(0.0, dot(detailN, uSunDir));
    float ndv = max(0.002, dot(detailN, V));
    float ndh = max(0.0, dot(detailN, H));
    float vdh = max(0.0, dot(V, H));

    float a2 = max(0.005, rough * rough * rough * rough);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-6);
    float F = 0.038 + 0.962 * pow(1.0 - vdh, 5.0);
    float G = 1.0 / (max(ndl, 0.08) * max(ndv, 0.08) * 3.8 + 0.25);
    vec3 sunSpec = SUN_COL * D * F * G * ndl * sunVis * 0.42;

    vec3 diffSun    = albedo * SUN_COL * ndl * sunVis * 1.05;
    vec3 diffSky    = albedo * SKY_COL * (0.34 + 0.66 * max(0.0, detailN.y)) * skyAO * 0.76;
    vec3 diffBounce = albedo * BOUNCE_COL * cloudBounce * (0.45 + 0.55 * (1.0 - max(0.0, detailN.y))) * 0.42;

    vec3 col = diffSun + diffSky + diffBounce + sunSpec;
    return applyShanshuiMist(col, p, rd, dist);
}

// ===================================================================== TERRAIN RAY MARCH
bool marchTerrain(vec3 ro, vec3 rd, float maxT, out float hitT, out vec4 hitData) {
    float t = 1.2;
    float prevT = t;

    for (int i = 0; i < 480; i++) {
        vec3 p = ro + rd * t;
        if (p.y > 620.0 && rd.y > 0.0) return false;
        vec4 td;
        float h = evalTerrainHeight(p.xz, td);
        float diff = p.y - h;
        if (diff <= 0.0) {
            float lo = prevT, hi = t;
            for (int b = 0; b < 9; b++) {
                float mid = 0.5 * (lo + hi);
                vec3 pm = ro + rd * mid;
                vec4 tm;
                float hm = evalTerrainHeight(pm.xz, tm);
                if (pm.y - hm <= 0.0) hi = mid;
                else lo = mid;
            }
            hitT = 0.5 * (lo + hi);
            evalTerrainHeight((ro + rd * hitT).xz, hitData);
            return true;
        }
        prevT = t;
        // Tight Lipschitz step for sheer vertical quartz-sandstone pillar walls (zero grazing ticks across 9s flight!)
        float minStep = 0.18 + t * 0.0018;
        float stepSz = max(minStep, min(diff * 0.17, 1.20 + t * 0.011));
        t += stepSz;
        if (t > maxT) break;
    }
    return false;
}

void main() {
    vec2 pNdc = (uv + uSubpixel / uRes) * 2.0 - 1.0;

    vec3 rd = normalize(
        uCamFwd
        + uCamRight * (pNdc.x * uTanHalfFov * uAspect)
        + uCamUp    * (pNdc.y * uTanHalfFov)
    );

    float maxT = 10500.0;
    float tTerr = maxT;
    vec4 tData = vec4(0.0);
    bool hitTerr = marchTerrain(uCamPos, rd, maxT, tTerr, tData);

    vec3 col;
    float finalT = maxT;
    if (hitTerr) {
        finalT = tTerr;
        col = shadeZhangjiajieRock(uCamPos + rd * tTerr, rd, tTerr, tData);
    } else {
        col = evalSkyWithClouds(rd);
    }

    if (finalT < maxT * 0.99) {
        float zEye = max(uZNear, dot(rd, uCamFwd) * finalT);
        float zNdc = ((uZFar + uZNear) * zEye - 2.0 * uZFar * uZNear) / ((uZFar - uZNear) * zEye);
        gl_FragDepth = clamp(0.5 * zNdc + 0.5, 0.0, 0.99999);
    } else {
        gl_FragDepth = 0.99999;
    }

    frag = vec4(max(vec3(0.0), col), 1.0);
}
