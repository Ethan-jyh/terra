#include "math.glsl"

in vec2 uv;
out vec4 frag;

layout(binding = 0) uniform sampler2D uTerrain;  // R=h, G=bankDist(<0 river), B=scree, A=wash
layout(binding = 1) uniform sampler2D uLight;    // R=sunShadow, G=skyAO, B=terracottaBounce, A=nearRiver
layout(binding = 5) uniform sampler3D uRockVol;  // 128^3 verified seamless 3D fractured sandstone volume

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

const vec3 SUN_COL    = vec3(3.95, 2.20, 1.15);  // Crisp golden Arizona desert sunrise light
const vec3 SKY_COL    = vec3(0.24, 0.43, 0.76);  // High-desert sapphire-azure dawn zenith sky
const vec3 BOUNCE_COL = vec3(1.62, 0.58, 0.23);  // Glowing Navajo sandstone terracotta canyon radiosity
const vec3 FOG_COOL   = vec3(0.38, 0.50, 0.70);  // Dry Arizona morning atmospheric blue
const vec3 FOG_WARM   = vec3(1.55, 0.88, 0.48);  // Warm sunrise golden Mie haze along distant mesas

const mat3 CLEAVE1 = mat3( 0.98,  0.18,  0.00, -0.18,  0.98,  0.00,  0.00,  0.00,  1.00);
const mat3 CLEAVE2 = mat3( 0.96,  0.00, -0.28,  0.00,  1.00,  0.00,  0.28,  0.00,  0.96);
const mat3 CLEAVE3 = mat3( 0.80, -0.12,  0.58,  0.10,  0.99,  0.08, -0.58,  0.00,  0.81);

// ===================================================================== TERRAIN SAMPLING & FAR MESAS
vec4 sampleTerrain(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uTerrain, clamp(tuv, 0.0003, 0.9997), 0.0);
}

vec4 sampleLight(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uLight, clamp(tuv, 0.0003, 0.9997), 0.0);
}

// Vast receding Colorado Plateau & iconic Vermilion Cliffs flat-topped mesas stretching 15km into golden dawn!
float farPlateauH(vec2 xz) {
    float base = 286.0 + (fbm2(xz * 0.00032 + vec2(1.7, -3.1), 4, 0.52) - 0.5) * 42.0;
    float distFar = smoothstep(1050.0, 2200.0, length(xz));
    vec2 wp = xz * 0.00050 + (fbm2(xz * 0.00024, 3, 0.5) - 0.5) * 0.52;
    float m1 = fbm2(wp + vec2(-2.4, 4.9), 5, 0.54);
    float crag = ridged2(xz * 0.0028 + vec2(5.1, -3.7), 4, 0.54);
    float mesa1 = smoothstep(0.42, 0.54, m1) * 155.0;
    float mesa2 = smoothstep(0.58, 0.68, m1) * 115.0;
    float h = base + distFar * (mesa1 + mesa2 + (crag - 0.45) * 32.0);
    return h;
}

float evalTerrainHeight(vec2 xz, out vec4 tData) {
    float edgeDist = max(abs(xz.x), abs(xz.y));
    if (edgeDist < uWorldSize * 0.490) {
        tData = sampleTerrain(xz);
        float blend = smoothstep(uWorldSize * 0.425, uWorldSize * 0.490, edgeDist);
        if (blend > 0.0) {
            float fh = farPlateauH(xz);
            tData.r = mix(tData.r, fh, blend);
            tData.g = mix(tData.g, 500.0, blend);
        }
        return tData.r;
    } else {
        tData = vec4(farPlateauH(xz), 500.0, 0.25, 0.55);
        return tData.r;
    }
}

vec3 calcTerrainNormal(vec2 xz, float dist) {
    float eps = clamp(0.40 + dist * 0.00058, 0.40, 4.5);
    vec4 d;
    float hL = evalTerrainHeight(xz - vec2(eps, 0.0), d);
    float hR = evalTerrainHeight(xz + vec2(eps, 0.0), d);
    float hD = evalTerrainHeight(xz - vec2(0.0, eps), d);
    float hU = evalTerrainHeight(xz + vec2(0.0, eps), d);
    return normalize(vec3(hL - hR, 2.0 * eps, hD - hU));
}

// ===================================================================== VERIFIED 3D SANDSTONE VOLUME
vec4 sampleRockVol(vec3 p, mat3 rot, vec3 scale) {
    vec3 uvw = (rot * p) / scale;
    float minS = min(min(scale.x, scale.y), scale.z);
    vec4 s = texture(uRockVol, uvw);
    vec3 g = transpose(rot) * (s.xyz / (scale / minS));
    return vec4(g, s.w);
}

// ===================================================================== GOLDEN ARIZONA DESERT SUNRISE SKY & CLOUDS
vec3 evalClearSky(vec3 rd) {
    float elev = max(0.0, rd.y);
    float s = max(0.0, dot(rd, uSunDir));

    vec3 zenith    = vec3(0.026, 0.088, 0.275);
    vec3 midSky    = vec3(0.155, 0.340, 0.635);
    vec3 horizCool = vec3(0.54, 0.66, 0.80);
    vec3 horizWarm = vec3(2.45, 1.25, 0.55);
    vec3 horiz = mix(horizCool, horizWarm, pow(s, 2.0) * 0.88 + 0.10);

    vec3 col = mix(horiz, midSky, 1.0 - exp(-elev * 6.5));
    col = mix(col, zenith, 1.0 - exp(-elev * 2.0));

    col += vec3(1.0, 0.70, 0.36) * (0.14 * pow(s, 6.0) + 0.58 * pow(s, 48.0) + 2.6 * pow(s, 420.0));
    col += vec3(30.0, 20.5, 11.5) * smoothstep(0.99974, 0.99993, s);
    return col;
}

vec3 evalSkyWithClouds(vec3 rd) {
    vec3 sky = evalClearSky(rd);
    if (rd.y <= 0.002) return sky;
    float s = max(0.0, dot(rd, uSunDir));

    // High windswept desert morning cirrus streaks glowing warm apricot-rose!
    {
        vec2 pHi = rd.xz * (5200.0 / (rd.y + 0.075)) + vec2(uTime * 14.0, -uTime * 5.0);
        vec2 sUv = vec2(pHi.x * 0.00016, pHi.y * 0.00044);
        float c1 = fbm2(sUv + fbm2(sUv * 2.0, 3, 0.5) * 0.55, 5, 0.54);
        float cHi = smoothstep(0.46, 0.82, c1) * smoothstep(0.012, 0.13, rd.y) * (1.0 - smoothstep(0.48, 0.88, rd.y));
        vec3 hiCol = mix(vec3(0.82, 0.80, 0.86), vec3(2.55, 1.38, 0.74), pow(s, 1.5) * 0.75 + 0.25);
        sky = mix(sky, hiCol, cHi * 0.56);
    }

    // Scattered sunlit altocumulus desert cloud bands catching fiery dawn underlighting
    {
        vec2 p = rd.xz * (2400.0 / (rd.y + 0.055)) + vec2(uTime * 8.0, -uTime * 3.0);
        vec2 wp = p * 0.00034 + (fbm2(p * 0.00016, 3, 0.5) - 0.5) * 0.48;
        float baseC = fbm2(wp, 5, 0.55);
        float cov = smoothstep(0.50, 0.78, baseC) * smoothstep(0.008, 0.14, rd.y) * (1.0 - smoothstep(0.38, 0.74, rd.y));
        if (cov > 0.001) {
            vec2 pSun = p + uSunDir.xz * 420.0;
            float occ = smoothstep(0.45, 0.82, fbm2(pSun * 0.00034, 4, 0.55));
            float lit = exp(-occ * 1.95);
            vec3 cDark = vec3(0.20, 0.21, 0.32);
            vec3 cLit  = mix(vec3(1.05, 0.86, 0.74), vec3(2.65, 1.44, 0.70), pow(s, 1.4));
            sky = mix(sky, mix(cDark, cLit, 0.30 + 0.70 * lit), cov * 0.78);
        }
    }
    return sky;
}

// RAZOR-CLEAR DRY ARIZONA HIGH-DESERT AIR! (Only distant mesas >1.5km fade cleanly into golden-violet sunrise haze!)
vec3 applyCanyonAtmosphere(vec3 col, vec3 pos, vec3 rd, float dist) {
    float s = max(0.0, dot(rd, uSunDir));
    float avgY = max(0.0, 0.5 * (pos.y + uCamPos.y));
    // Crisp high-desert visibility: foreground canyon & emerald river stay 100% razor-clear (ZERO milky wash!)
    float density = 0.000072 * exp(-avgY * 0.0022) + 0.000018;
    float fogAmt = 1.0 - exp(-dist * density);

    // Subtle golden atmospheric dust scatter strictly in far distant canyon bends (dist > 950m!)
    float farGorge = smoothstep(160.0, 20.0, pos.y) * (1.0 - exp(-max(0.0, dist - 900.0) * 0.00022)) * 0.22;
    float totalHaze = sat(fogAmt + farGorge);

    vec3 fogCol = mix(FOG_COOL, FOG_WARM, pow(s, 2.5) * 0.82 + farGorge * 0.35);
    fogCol = mix(fogCol, evalClearSky(normalize(vec3(rd.x, max(0.015, rd.y), rd.z))), smoothstep(2200.0, 8500.0, dist) * 0.68);
    return mix(col, fogCol, totalHaze);
}

// ===================================================================== AUTHENTIC NAVAJO SANDSTONE STRATIGRAPHY ALBEDO
vec3 evalSandstoneStratigraphy(vec3 p, float cliffMask, float scree, float wash, float bankDist, float rockVar, float cavity) {
    float yS = p.y + p.x * 0.016 - p.z * 0.011 + (fbm2(p.xz * 0.0022, 3, 0.5) - 0.5) * 14.0;

    float bandMacro = fbm2(vec2(yS * 0.032, 1.7), 4, 0.54);
    float bandMed   = fbm2(vec2(yS * 0.125, 7.3), 3, 0.52);
    float bandFine  = sin(yS * 0.78 + bandMed * 4.5) * 0.5 + 0.5;

    vec3 navajoApricot = vec3(0.47, 0.215, 0.108);
    vec3 kayentaRed    = vec3(0.32, 0.115, 0.064);
    vec3 coconinoBuff  = vec3(0.55, 0.370, 0.235);
    vec3 supaiMaroon   = vec3(0.21, 0.082, 0.054);
    vec3 desertSand    = vec3(0.46, 0.305, 0.185);

    vec3 rock = mix(kayentaRed, navajoApricot, smoothstep(0.28, 0.74, bandMacro));
    float buffRibbon = smoothstep(0.66, 0.85, bandMed) * (0.5 + 0.5 * bandFine);
    rock = mix(rock, coconinoBuff, buffRibbon * 0.76);
    float maroonSeam = smoothstep(0.70, 0.89, 1.0 - bandMed) * smoothstep(210.0, 65.0, p.y);
    rock = mix(rock, supaiMaroon, maroonSeam * 0.68);
    rock = mix(rock, mix(navajoApricot, coconinoBuff, 0.42 * bandFine), smoothstep(195.0, 275.0, p.y) * 0.45);

    // Authentic dark blue-black manganese-iron vertical Desert Varnish tapestries on steep canyon cliffs!
    float varnishU = p.x * 0.088 + p.z * 0.088 + fbm2(p.xz * 0.025, 2, 0.5) * 3.5;
    float vStreak1 = fbm2(vec2(varnishU, p.y * 0.0055), 4, 0.56);
    float vStreak2 = ridged2(vec2(varnishU * 2.4 + 4.1, p.y * 0.0085), 3, 0.55);
    float varnish  = smoothstep(0.50, 0.78, vStreak1 * 0.65 + vStreak2 * 0.35)
                   * cliffMask * smoothstep(55.0, 115.0, p.y);
    rock = mix(rock, vec3(0.048, 0.040, 0.052), varnish * 0.78);

    // Rugged, rich, dark-terracotta & rust-ochre talus rubble cones (NEVER smooth pale pink!)
    float rubbleTex = fbm2(p.xz * 0.22, 4, 0.58);
    float rubbleCrag = ridged2(p.xz * 0.45, 3, 0.55);
    vec3 talusDark = vec3(0.23, 0.105, 0.062);
    vec3 talusWarm = vec3(0.41, 0.215, 0.118);
    vec3 talusCol  = mix(talusDark, talusWarm, sat(rubbleTex * 0.65 + rubbleCrag * 0.35));
    rock = mix(rock, talusCol, scree * (1.0 - cliffMask * 0.72) * 0.68);

    // Golden-tan alluvial sand & river cobbles strictly on the shallow inner-bend point-bar beach!
    float sandBeach = smoothstep(18.0, 0.5, bankDist) * smoothstep(9.0, 0.4, p.y);
    vec3 riverSand  = vec3(0.48, 0.355, 0.220) * (0.78 + 0.44 * vnoise2(p.xz * 2.1));
    rock = mix(rock, riverSand, sandBeach * 0.82);

    // Windswept desert plateau sandstone dust & dry arroyo washes
    rock = mix(rock, desertSand * (0.84 + 0.32 * rockVar), wash * (1.0 - cliffMask) * 0.46);

    rock *= cavity;
    return rock;
}

// Clean un-double-fogged rock shader for TRUE RAYTRACED COLORADO RIVER MIRROR REFLECTIONS!
vec3 shadeCanyonRockRefl(vec3 p, vec4 tData) {
    vec3 N = calcTerrainNormal(p.xz, 180.0);
    vec4 lData = sampleLight(p.xz);
    float edgeFade = 1.0 - smoothstep(uWorldSize * 0.42, uWorldSize * 0.49, max(abs(p.x), abs(p.z)));
    float sunVis = mix(sat(dot(N, uSunDir) * 1.45), lData.r, edgeFade);
    float skyAO  = mix(0.80, lData.g, edgeFade);
    float bounce = lData.b * edgeFade;

    float cliffMask = smoothstep(0.84, 0.32, N.y);
    float rockVar = fbm2(p.xz * 0.025, 3, 0.52);
    vec3 albedo = evalSandstoneStratigraphy(p, cliffMask, tData.b, tData.a, tData.g, rockVar, 0.94);

    float ndl = max(0.0, dot(N, uSunDir));
    return albedo * SUN_COL * ndl * sunVis * 1.02
         + albedo * SKY_COL * (0.34 + 0.66 * max(0.0, N.y)) * skyAO * 0.72
         + albedo * BOUNCE_COL * bounce * (0.45 + 0.55 * (1.0 - max(0.0, N.y))) * skyAO * 0.88;
}

// ===================================================================== FULL 4K GRAND CANYON ROCK SHADER
vec3 shadeCanyonRock(vec3 p, vec3 rd, float dist, vec4 tData) {
    vec3 N = calcTerrainNormal(p.xz, dist);
    vec4 lData = sampleLight(p.xz);
    float edgeFade = 1.0 - smoothstep(uWorldSize * 0.42, uWorldSize * 0.49, max(abs(p.x), abs(p.z)));
    float sunVis = mix(sat(dot(N, uSunDir) * 1.45), lData.r, edgeFade);
    float skyAO  = mix(0.82, lData.g, edgeFade);
    float bounce = lData.b * edgeFade;

    float bankDist = tData.g;
    float scree    = tData.b;
    float wash     = tData.a;
    float cliffMask = smoothstep(0.84, 0.30, N.y);

    // 1. VERIFIED 3D SANDSTONE CLEAVAGE VOLUME + HORIZONTAL BEDDING RELIEF + RUGGED TALUS RUBBLE!
    vec4 vMacro = sampleRockVol(p, CLEAVE1, vec3(135.0, 54.0, 135.0));
    vec4 vMid   = sampleRockVol(p + vec3(19.0, 41.0, 73.0), CLEAVE2, vec3(32.0, 15.0, 32.0));
    vec4 vFine  = sampleRockVol(p - vec3(11.0, 7.0, 19.0), CLEAVE3, vec3(8.5, 4.8, 8.5));

    float fMid   = 1.0 - smoothstep(950.0, 3200.0, dist);
    float fFine  = 1.0 - smoothstep(320.0, 1450.0, dist);
    float fMicro = 1.0 - smoothstep(140.0, 650.0, dist);

    vec3 rockSlope = vMacro.xyz * 0.35 + vMid.xyz * 0.48 * fMid + vFine.xyz * 0.44 * fFine;

    if (fFine > 0.01) {
        float yS = p.y + p.x * 0.016 - p.z * 0.011;
        float bedGrad = cos(yS * 1.38 + vMacro.w * 2.8) * 0.34 + cos(yS * 3.9 + vMid.w * 3.0) * 0.16;
        vec3 jnt = basaltColumns(p.xz * 0.11 + N.xz * 0.15);
        float vCrack = smoothstep(0.065, 0.008, jnt.x) * cliffMask;
        // Sharp chunky rubble/cobble normal bump on talus aprons so scree fans look crisp & rocky!
        vec3 talusJnt = basaltColumns(p.xz * 0.55);
        float talusBump = (talusJnt.y - 0.5) * 0.38 * scree * (1.0 - cliffMask);
        rockSlope += vec3(
            (jnt.y - 0.5) * 0.25 * cliffMask + talusBump,
            bedGrad * cliffMask,
            (jnt.z - 0.5) * 0.25 * cliffMask + (talusJnt.z - 0.5) * 0.38 * scree * (1.0 - cliffMask)
        ) * fFine;
        skyAO *= (1.0 - vCrack * 0.38 * fFine);
    }

    if (fMicro > 0.01) {
        vec3 g1 = noised2(p.xz * 1.65 + vec2(p.y * 1.4, -p.y * 0.9));
        vec3 g2 = noised2(p.xz * 5.40 - vec2(p.y * 3.6, p.y * 2.2));
        rockSlope += vec3(g1.y * 0.24 + g2.y * 0.11, (g1.x - 0.5) * 0.18, g1.z * 0.24 + g2.z * 0.11) * fMicro;
    }

    rockSlope -= N * dot(rockSlope, N);
    float slopeAmp = (0.48 + 0.54 * cliffMask) * (1.0 - wash * 0.32);
    vec3 detailN = normalize(N + rockSlope * slopeAmp * inversesqrt(1.0 + 0.55 * dot(rockSlope, rockSlope)));

    float cavity = mix(0.54, 1.18, clamp(vMacro.w * 0.35 + vMid.w * 0.38 + vFine.w * 0.27, 0.0, 1.0));
    skyAO *= mix(1.0, cavity, 0.58 * (1.0 - wash * 0.35));

    // 2. STRATIGRAPHY ALBEDO + WET RIVERBANK RIM
    float rockVar = fbm2(p.xz * 0.024, 4, 0.54);
    vec3 albedo = evalSandstoneStratigraphy(p, cliffMask, scree, wash, bankDist, rockVar, cavity);

    float wetEdge = (1.0 - smoothstep(0.15, 2.0, p.y)) * smoothstep(10.0, -1.0, bankDist);
    albedo *= mix(1.0, 0.42, wetEdge);
    float rough = mix(mix(0.80, 0.86, scree), 0.12, wetEdge);

    // 3. PHYSICAL PBR LIGHTING + MULTI-BOUNCE TERRACOTTA CANYON RADIOSITY
    vec3 V = -rd;
    vec3 H = normalize(uSunDir + V);
    float ndl = max(0.0, dot(detailN, uSunDir));
    float ndv = max(0.002, dot(detailN, V));
    float ndh = max(0.0, dot(detailN, H));
    float vdh = max(0.0, dot(V, H));

    float a2 = max(0.004, rough * rough * rough * rough);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-6);
    float F0 = mix(0.036, 0.055, wetEdge);
    float F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float G = 1.0 / (max(ndl, 0.08) * max(ndv, 0.08) * 3.8 + 0.25);
    vec3 sunSpec = SUN_COL * D * F * G * ndl * sunVis * 0.44;

    vec3 diffSun = albedo * SUN_COL * ndl * sunVis * 0.98;
    vec3 diffSky = albedo * SKY_COL * (0.28 + 0.72 * max(0.0, detailN.y)) * skyAO * 0.66;
    float sideFace = 0.44 + 0.56 * (1.0 - max(0.0, detailN.y));
    vec3 diffBounce = albedo * BOUNCE_COL * bounce * sideFace * skyAO * 0.95;

    vec3 R = reflect(rd, detailN);
    vec3 wetSpec = evalSkyWithClouds(vec3(R.x, max(0.02, R.y), R.z)) * (F0 + (1.0 - F0) * pow(1.0 - ndv, 5.0)) * wetEdge * 0.85;

    vec3 col = diffSun + diffSky + diffBounce + sunSpec + wetSpec;
    return applyCanyonAtmosphere(col, p, rd, dist);
}

// ===================================================================== TERRAIN RAY MARCH
bool marchTerrain(vec3 ro, vec3 rd, float maxT, int maxSteps, out float hitT, out vec4 hitData) {
    float t = 1.2;
    float prevT = t;

    for (int i = 0; i < maxSteps; i++) {
        vec3 p = ro + rd * t;
        if (p.y > 700.0 && rd.y > 0.0) return false;
        vec4 td;
        float h = evalTerrainHeight(p.xz, td);
        float diff = p.y - h;
        if (diff <= 0.0) {
            float lo = prevT, hi = t;
            for (int b = 0; b < 8; b++) {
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
        float minStep = 0.25 + t * 0.0024;
        float stepSz = max(minStep, min(diff * 0.30, 2.2 + t * 0.016));
        t += stepSz;
        if (t > maxT) break;
    }
    return false;
}

// ===================================================================== JEWEL-EMERALD COLORADO RIVER + CRISP RAYTRACED CANYON MIRROR!
vec3 shadeRiver(vec3 p, vec3 rd, float dist, float bedH, vec4 tData) {
    vec4 lData = sampleLight(p.xz);
    float sunVis = lData.r;
    float skyAO  = lData.g;
    float bounce = lData.b;

    float depth = max(0.0, -bedH);

    // Subtle glassy canyon river surface wind-ripples (calm enough to mirror towering red-rock cliffs clearly!)
    float lodFade = 1.0 - smoothstep(550.0, 2400.0, dist);
    vec2 flowUv1 = p.xz * 0.18 + vec2(uTime * 0.30, -uTime * 0.24);
    vec2 flowUv2 = p.xz * 0.62 - vec2(uTime * 0.48,  uTime * 0.36);
    vec2 flowUv3 = p.xz * 1.95 + vec2(uTime * 0.85,  uTime * 0.60);

    vec3 n1 = noised2(flowUv1);
    vec3 n2 = noised2(flowUv2);
    vec3 n3 = noised2(flowUv3);
    vec2 slope = (n1.yz * 0.016 + n2.yz * 0.014 + n3.yz * 0.009 * lodFade) * (0.45 + 0.55 * smoothstep(0.0, 2.5, depth));
    vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));

    vec3 V = -rd;
    float ndv = max(0.005, dot(N, V));
    float fresnel = 0.025 + 0.975 * pow(1.0 - ndv, 4.6);

    // 1. Iconic Page, AZ Deep Jewel-Emerald-Jade Colorado River Color + Clear Shallow Golden Sandbar Shoals!
    vec3 deepJade     = vec3(0.004, 0.044, 0.036);
    vec3 midEmerald   = vec3(0.016, 0.132, 0.098);
    vec3 shallowBed   = vec3(0.42, 0.30, 0.17) * (0.74 + 0.48 * fbm2(p.xz * 0.38, 3, 0.5));

    vec3 trans = exp(-depth * vec3(0.92, 0.26, 0.38));
    vec3 waterBody = mix(deepJade, midEmerald, exp(-depth * 0.26));
    waterBody *= (0.44 + 0.78 * sunVis + 0.32 * bounce);
    vec3 bedLit = shallowBed * (SUN_COL * sunVis * 0.58 + SKY_COL * skyAO * 0.42 + BOUNCE_COL * bounce * 0.48);
    vec3 refracted = mix(waterBody, bedLit, trans * 0.88);

    // 2. CRISP, UN-DOUBLE-FOGGED RAYTRACED MIRROR REFLECTION OF THE SUNLIT RED CANYON WALLS & GOLDEN SKY!
    vec3 R = reflect(rd, N);
    R.y = max(0.004, R.y);
    float rHitT;
    vec4 rData;
    vec3 reflected;
    if (marchTerrain(p + vec3(0.0, 0.35, 0.0), R, 1800.0, 84, rHitT, rData)) {
        reflected = shadeCanyonRockRefl(p + R * rHitT, rData);
    } else {
        reflected = evalSkyWithClouds(R);
    }

    vec3 H = normalize(uSunDir + V);
    float ndh = max(0.0, dot(N, H));
    reflected += SUN_COL * (pow(ndh, 460.0) * 16.0 + pow(ndh, 48.0) * 0.25) * sunVis;

    // Blend emerald jewel water + mirrored red-rock cliffs cleanly (mirror stays crisp even from high overlook!)
    float reflMix = clamp(fresnel * 1.15 + 0.14, 0.16, 0.92);
    vec3 col = mix(refracted, reflected, reflMix);

    // Subtle crisp sunlit shoreline edge ripple only right at shallow pebbles (< 0.20m)
    float edgeRipple = smoothstep(0.22, 0.02, depth) * smoothstep(0.50, 0.86, fbm2(p.xz * 0.90 - uTime * 0.2, 3, 0.5));
    col = mix(col, vec3(0.62, 0.65, 0.68) * (0.42 + 0.58 * sunVis), edgeRipple * 0.25);

    return applyCanyonAtmosphere(col, p, rd, dist);
}

// ===================================================================== MAIN
void main() {
    vec2 pNdc = (uv + uSubpixel / uRes) * 2.0 - 1.0;

    vec3 rd = normalize(
        uCamFwd
        + uCamRight * (pNdc.x * uTanHalfFov * uAspect)
        + uCamUp    * (pNdc.y * uTanHalfFov)
    );

    float maxT = 14500.0;
    float tTerr = maxT;
    vec4 tData = vec4(0.0);
    bool hitTerr = marchTerrain(uCamPos, rd, maxT, 440, tTerr, tData);

    float tRiver = maxT;
    bool hitRiver = false;
    vec4 rData = vec4(0.0);
    float bedH = 10.0;

    if (rd.y < -0.0005 && uCamPos.y > 0.05) {
        float tPlane = -uCamPos.y / rd.y;
        if (tPlane > 1.0 && tPlane < maxT && (!hitTerr || tPlane < tTerr + 0.5)) {
            vec3 ps = uCamPos + rd * tPlane;
            bedH = evalTerrainHeight(ps.xz, rData);
            if (bedH < 0.02 && max(abs(ps.x), abs(ps.z)) < uWorldSize * 0.485) {
                hitRiver = true;
                tRiver = tPlane;
            }
        }
    }

    vec3 col;
    float finalT = maxT;

    if (hitRiver && (!hitTerr || tRiver < tTerr)) {
        finalT = tRiver;
        col = shadeRiver(uCamPos + rd * tRiver, rd, tRiver, bedH, rData);
    } else if (hitTerr) {
        finalT = tTerr;
        col = shadeCanyonRock(uCamPos + rd * tTerr, rd, tTerr, tData);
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
