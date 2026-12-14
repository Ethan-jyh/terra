#include "math.glsl"

// Wonder 4: Norway Lofoten Golden-Sunset Fjord (Reinefjord / Olstinden)!
// Combines:
// - 4096^2 snow-streaked coastal Arctic granite peaks & wet rocky skerries + 140k 3D Nordic spruces & coastal boulders
// - Verified 3-band GPU FFT North Atlantic swells (uSea0/1/2) transitioning smoothly into mirror-calm sheltered fjord bay
// - Blazing Arctic golden-coral sunset sky + backlit purple-gold stratocumulus cloud deck (watershed/08-last-light inspired!)
// - TRUE un-double-fogged raytraced fjord mirror reflections of peaks & sunset clouds + molten sun-path glitter!
in vec2 uv;
out vec4 frag;

layout(binding = 0) uniform sampler2D uTerrain;  // R=h, G=shelterMask, B=snowMask, A=coastH
layout(binding = 1) uniform sampler2D uLight;    // R=sunShadow, G=skyAO, B=bounce, A=concavity
layout(binding = 2) uniform sampler2D uSea0;     // 220m FFT North Atlantic swell cascade
layout(binding = 3) uniform sampler2D uSea1;     // 46m FFT wind-chop cascade
layout(binding = 4) uniform sampler2D uSea2;     // 9.5m FFT capillary ripple cascade
layout(binding = 5) uniform sampler3D uRockVol;  // 128^3 verified 3D fractured granite volume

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

// Dramatic Arctic Golden-Hour Sunset Palette (blazing warm amber-gold sun + deep cool Nordic twilight-cobalt sky!)
const vec3 SUN_COL    = vec3(5.20, 2.35, 0.92);
const vec3 SKY_COL    = vec3(0.22, 0.34, 0.68);
const vec3 BOUNCE_COL = vec3(1.15, 0.62, 0.38);
const vec3 FOG_COOL   = vec3(0.26, 0.34, 0.56);
const vec3 FOG_WARM   = vec3(2.25, 1.05, 0.52);

const mat3 CLEAVE1 = mat3( 0.98,  0.16,  0.00, -0.16,  0.98,  0.00,  0.00,  0.00,  1.00);
const mat3 CLEAVE2 = mat3( 0.95,  0.00, -0.31,  0.00,  1.00,  0.00,  0.31,  0.00,  0.95);
const mat3 CLEAVE3 = mat3( 0.80, -0.10,  0.59,  0.10,  0.99,  0.08, -0.59,  0.00,  0.80);

// ===================================================================== TERRAIN & DISTANT LOFOTEN ARCHIPELAGO WALL
vec4 sampleTerrain(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uTerrain, clamp(tuv, 0.0003, 0.9997), 0.0);
}

vec4 sampleLight(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uLight, clamp(tuv, 0.0003, 0.9997), 0.0);
}

// Distant Lofoten Wall islands flanking left/right beyond the fjord while keeping the golden sunset ocean horizon open!
float farLofotenH(vec2 xz) {
    // Open Arctic ocean corridor looking straight toward the sunset sun (center-right)
    float sunCorridor = smoothstep(420.0, 2200.0, abs(xz.x - 420.0 - xz.y * 0.14));
    float farFade = smoothstep(-1400.0, -3200.0, xz.y);
    vec2 wp = xz * 0.00038 + (vec2(fbm2(xz * 0.0002, 3, 0.5), fbm2(xz * 0.0002 + 5.1, 3, 0.5)) - 0.5) * 0.6;
    float r = ridged2(wp, 5, 0.56);
    float islands = (-26.0 + 420.0 * pow(r, 1.65)) * sunCorridor * (1.0 - 0.55 * farFade);
    return max(-32.0, islands);
}

float evalTerrainHeight(vec2 xz, out vec4 tData) {
    float edgeDist = max(abs(xz.x), abs(xz.y));
    if (edgeDist < uWorldSize * 0.488) {
        tData = sampleTerrain(xz);
        float blend = smoothstep(uWorldSize * 0.415, uWorldSize * 0.488, edgeDist);
        if (blend > 0.0) {
            float fh = farLofotenH(xz);
            tData.r = mix(tData.r, fh, blend);
            tData.g = mix(tData.g, 0.15, blend);
            tData.b = mix(tData.b, smoothstep(185.0, 380.0, fh), blend);
        }
        return tData.r;
    } else {
        float fh = farLofotenH(xz);
        tData = vec4(fh, 0.12, smoothstep(185.0, 380.0, fh), fh);
        return fh;
    }
}

vec3 calcTerrainNormal(vec2 xz, float dist) {
    float eps = clamp(0.45 + dist * 0.0005, 0.45, 5.5);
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

// ===================================================================== BLAZING ARCTIC SUNSET SKY & BACKLIT CLOUDS (watershed/08-last-light!)
vec3 evalClearSky(vec3 rd) {
    float elev = max(0.0, rd.y);
    float s = max(0.0, dot(rd, uSunDir));

    vec3 zenith    = vec3(0.015, 0.048, 0.225);   // Deep cobalt-indigo Nordic twilight sky
    vec3 midSky    = vec3(0.115, 0.225, 0.540);   // Rich crisp twilight blue
    vec3 roseBand  = vec3(1.18, 0.40, 0.46);      // Vibrant Arctic coral-rose sunset belt
    vec3 horizCool = vec3(0.42, 0.38, 0.54);
    vec3 horizWarm = vec3(3.40, 1.25, 0.42);      // Molten amber-gold horizon right behind the sun
    vec3 horiz = mix(horizCool, horizWarm, pow(s, 2.2) * 0.90 + 0.08);

    vec3 col = mix(horiz, roseBand, smoothstep(0.01, 0.095, elev) * (1.0 - smoothstep(0.095, 0.25, elev)) * (0.48 + 0.52 * pow(s, 1.4)));
    col = mix(col, midSky, 1.0 - exp(-elev * 5.8));
    col = mix(col, zenith, 1.0 - exp(-elev * 2.0));

    // Focused radiant sunset aureole + clean sun disc
    col += vec3(1.0, 0.54, 0.22) * (0.16 * pow(s, 6.0) + 0.72 * pow(s, 38.0) + 3.4 * pow(s, 320.0));
    col += vec3(28.0, 15.5, 6.5) * smoothstep(0.99968, 0.99991, s);
    return col;
}

vec3 evalSkyWithClouds(vec3 rd) {
    vec3 sky = evalClearSky(rd);
    if (rd.y <= 0.002) return sky;
    float s = max(0.0, dot(rd, uSunDir));

    // 1. High delicate rose-gold cirrus streaks
    vec2 pHi = rd.xz * (5200.0 / (rd.y + 0.09)) + vec2(uTime * 10.0, -uTime * 4.0);
    vec2 sUv = vec2(pHi.x * 0.00018, pHi.y * 0.00048);
    float cHi = smoothstep(0.48, 0.84, fbm2(sUv + fbm2(sUv * 1.8, 3, 0.5) * 0.5, 5, 0.54))
              * smoothstep(0.015, 0.14, rd.y) * (1.0 - smoothstep(0.55, 0.92, rd.y));
    vec3 hiCol = mix(vec3(0.58, 0.38, 0.50), vec3(2.85, 1.18, 0.55), pow(s, 1.5) * 0.84 + 0.16);
    sky = mix(sky, hiCol, cHi * 0.44);

    // 2. DRAMATIC BACKLIT NORDIC STRATOCUMULUS CLOUDS (deep dark slate-violet bellies rimmed in molten liquid gold — matching watershed/08-last-light!)
    vec2 pLo = rd.xz * (2200.0 / (rd.y + 0.115)) + vec2(uTime * 15.0, -uTime * 6.0);
    vec2 wLo = vec2(fbm2(pLo * 0.00048, 3, 0.52), fbm2(pLo * 0.00048 + vec2(6.3, -4.1), 3, 0.52)) - 0.5;
    float cBase = fbm2(pLo * 0.00054 + wLo * 0.55, 5, 0.56);
    float cDetail = fbm2(pLo * 0.00155 + vec2(3.1, -5.7), 4, 0.55);
    float cShape = cBase * 0.72 + cDetail * 0.28;
    float cloudCov = smoothstep(0.46, 0.72, cShape) * smoothstep(0.015, 0.11, rd.y) * (1.0 - smoothstep(0.45, 0.80, rd.y));

    if (cloudCov > 0.002) {
        float cSun = fbm2((pLo + uSunDir.xz * 260.0) * 0.00054 + wLo * 0.55, 4, 0.55);
        float rimLit = smoothstep(0.74, 0.38, cSun) * smoothstep(0.44, 0.65, cShape);
        float thickBelly = smoothstep(0.50, 0.78, cShape);

        // Deep dramatic violet-indigo cloud undersides (rich cinematic contrast against the golden sky!)
        vec3 darkBelly = mix(vec3(0.048, 0.062, 0.135), vec3(0.18, 0.10, 0.16), pow(s, 2.0));
        vec3 warmRim   = mix(vec3(1.65, 0.72, 0.52), vec3(4.10, 1.65, 0.52), pow(s, 1.6));
        vec3 cloudCol  = mix(warmRim, darkBelly, thickBelly * (1.0 - rimLit * 0.68));
        cloudCol += vec3(3.6, 1.45, 0.45) * pow(s, 4.2) * (1.0 - thickBelly * 0.72) * 0.85;

        sky = mix(sky, cloudCol, cloudCov * 0.92);
    }
    return sky;
}

vec3 applyArcticSunsetAir(vec3 col, vec3 pos, vec3 rd, float dist) {
    float s = max(0.0, dot(rd, uSunDir));
    float avgY = max(0.0, 0.5 * (pos.y + uCamPos.y));
    // Crisp clear Arctic air (only soft golden forward-scatter directly in the sun corridor — keeps foreground cliffs deep & rich!)
    float density = 0.000088 * exp(-avgY * 0.0020) + 0.000024;
    float fogAmt = 1.0 - exp(-dist * density);

    vec3 fogCol = mix(FOG_COOL, FOG_WARM, pow(s, 5.2) * 0.80);
    fogCol = mix(fogCol, evalClearSky(normalize(vec3(rd.x, max(0.012, rd.y), rd.z))), smoothstep(3200.0, 13000.0, dist) * 0.62);
    return mix(col, fogCol, sat(fogAmt));
}

// ===================================================================== SHADE LOFOTEN ARCTIC GRANITE, SNOW COULOIRS & COASTAL MOSS
vec3 shadeLofotenCore(vec3 p, vec3 rd, float dist, vec4 tData, bool isRefl) {
    vec3 N = calcTerrainNormal(p.xz, dist);
    vec4 lData = sampleLight(p.xz);
    float edgeFade = 1.0 - smoothstep(uWorldSize * 0.415, uWorldSize * 0.488, max(abs(p.x), abs(p.z)));
    float sunVis = mix(sat(dot(N, uSunDir) * 1.45), lData.r, edgeFade);
    float skyAO  = mix(0.76, lData.g, edgeFade);
    float bounce = mix(0.32, lData.b, edgeFade);
    float concav = lData.a * edgeFade;

    float cliffMask = smoothstep(0.84, 0.36, N.y);

    // 1. TRI-SCALE 3D FRACTURED ARCTIC GNEISS / GRANITE ROCK VOLUME
    vec4 vMacro = sampleRockVol(p, CLEAVE1, vec3(90.0, 82.0, 90.0));
    vec4 vMid   = sampleRockVol(p + vec3(19.0, 41.0, 73.0), CLEAVE2, vec3(24.0, 21.0, 24.0));
    vec4 vFine  = sampleRockVol(p - vec3(11.0, 7.0, 19.0), CLEAVE3, vec3(6.8, 6.2, 6.8));

    float fMid   = 1.0 - smoothstep(1400.0, 5000.0, dist);
    float fFine  = 1.0 - smoothstep(420.0, 1850.0, dist);
    float fMicro = isRefl ? 0.0 : (1.0 - smoothstep(150.0, 700.0, dist));

    vec3 rockSlope = vMacro.xyz * 0.36 + vMid.xyz * 0.48 * fMid + vFine.xyz * 0.44 * fFine;
    if (fMicro > 0.01) {
        vec3 g1 = noised2(p.xz * 1.5 + vec2(p.y * 1.0, -p.y * 0.7));
        vec3 g2 = noised2(p.xz * 4.8 - vec2(p.y * 2.6, p.y * 1.8));
        rockSlope += vec3(g1.y * 0.22 + g2.y * 0.10, (g1.x - 0.5) * 0.14, g1.z * 0.22 + g2.z * 0.10) * fMicro;
    }
    rockSlope -= N * dot(rockSlope, N);

    vec3 rockN = normalize(N + rockSlope * (0.44 + 0.54 * cliffMask) * inversesqrt(1.0 + 0.55 * dot(rockSlope, rockSlope)));
    float cavity = mix(0.44, 1.18, clamp(vMacro.w * 0.35 + vMid.w * 0.38 + vFine.w * 0.27, 0.0, 1.0));

    // 2. DARK ARCTIC COASTAL GRANITE + WET BLACK INTERTIDAL ZONE + SUBARCTIC MOSS & TUNDRA GRASS + FRACTURED SNOW!
    float rockVar  = fbm2(p.xz * 0.012, 4, 0.54);
    float microTex = fbm2(p.xz * 0.24, 4, 0.55);

    vec3 darkGneiss = vec3(0.055, 0.060, 0.072);  // Iconic dark weathered Lofoten gabbro/granite
    vec3 greyGneiss = vec3(0.165, 0.172, 0.182);
    vec3 rockCol = mix(darkGneiss, greyGneiss, sat(rockVar * 0.65 + (1.0 - cliffMask) * 0.35)) * cavity;

    // Wet dark glossy intertidal tidal splash zone (y < 4.8m)!
    float wetBand = 1.0 - smoothstep(1.2, 5.2, p.y + (microTex - 0.5) * 1.8);
    rockCol *= mix(1.0, 0.42, wetBand);

    // Rich dark subarctic coastal tundra moss & heather on gentle low coastal shelves & skerries (y = 4..145m)
    float mossAlt   = smoothstep(2.8, 9.0, p.y) * (1.0 - smoothstep(105.0, 195.0, p.y + (rockVar - 0.5) * 45.0));
    float mossSlope = smoothstep(0.52, 0.82, rockN.y);
    float mossMask  = sat(mossAlt * mossSlope);
    vec3 tundraMoss = mix(vec3(0.036, 0.068, 0.028), vec3(0.105, 0.118, 0.038), microTex);
    vec3 albedo = mix(rockCol, tundraMoss, mossMask * 0.90);

    // 3. CRISP MICRO-CREVICE ARCTIC SNOW (dusting sharp granite ledges & couloirs above 175m — glows rose-gold in sunset!)
    float snowLine = 175.0 + (rockVar - 0.5) * 75.0 - concav * 55.0;
    float altFrac  = smoothstep(snowLine - 30.0, snowLine + 110.0, p.y);
    float ledgeCatch = smoothstep(0.45, 0.78, rockN.y + concav * 0.22 + (1.0 - vMid.w) * 0.18);
    float cragDust   = smoothstep(0.36, 0.68, rockN.y + (1.0 - vFine.w) * 0.24) * smoothstep(235.0, 390.0, p.y) * 0.74;
    float snowMask   = sat(max(altFrac * ledgeCatch, cragDust));
    snowMask = smoothstep(0.20, 0.74, snowMask + (microTex - 0.5) * 0.26);

    vec3 detailN = normalize(mix(rockN, N, snowMask * 0.68));
    detailN = normalize(mix(detailN, N, mossMask * 0.42));

    vec3 snowAlbedo = mix(vec3(0.76, 0.82, 0.92), vec3(0.95, 0.94, 0.96), smoothstep(0.25, 0.85, snowMask));
    albedo = mix(albedo, snowAlbedo, snowMask);
    float rough = mix(mix(0.74, 0.88, mossMask), 0.36, snowMask);
    rough = mix(rough, 0.18, wetBand * (1.0 - snowMask)); // gleaming wet intertidal rock sheen!

    skyAO *= mix(1.0, cavity, 0.58 * (1.0 - snowMask * 0.65));

    // 4. PHYSICAL PBR LIGHTING (Low Molten Sunset Light + Deep Twilight Cobalt Sky + Warm Sea Bounce!)
    vec3 V = -rd;
    vec3 H = normalize(uSunDir + V);
    float ndl = max(0.0, dot(detailN, uSunDir));
    float ndv = max(0.002, dot(detailN, V));
    float ndh = max(0.0, dot(detailN, H));
    float vdh = max(0.0, dot(V, H));

    float a2 = max(0.004, rough * rough * rough * rough);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-6);
    float F = 0.04 + 0.96 * pow(1.0 - vdh, 5.0);
    float G = 1.0 / (max(ndl, 0.08) * max(ndv, 0.08) * 3.8 + 0.25);
    vec3 sunSpec = SUN_COL * D * F * G * ndl * sunVis * mix(0.42, 0.95, wetBand);

    vec3 diffSun    = albedo * SUN_COL * ndl * sunVis * 1.02;
    vec3 diffSky    = albedo * SKY_COL * (0.34 + 0.66 * max(0.0, detailN.y)) * skyAO * mix(0.68, 0.92, snowMask);
    vec3 diffBounce = albedo * BOUNCE_COL * bounce * (0.45 + 0.55 * (1.0 - max(0.0, detailN.y))) * 0.24;

    return diffSun + diffSky + diffBounce + sunSpec;
}

vec3 shadeLofotenTerrain(vec3 p, vec3 rd, float dist, vec4 tData) {
    return applyArcticSunsetAir(shadeLofotenCore(p, rd, dist, tData, false), p, rd, dist);
}

// ===================================================================== TERRAIN RAY MARCH
bool marchTerrain(vec3 ro, vec3 rd, float maxT, out float hitT, out vec4 hitData) {
    float t = 1.5;
    float prevT = t;
    for (int i = 0; i < 480; i++) {
        vec3 p = ro + rd * t;
        if (p.y > 760.0 && rd.y > 0.0) return false;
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
        float minStep = 0.20 + t * 0.0018;
        float stepSz = max(minStep, min(diff * 0.22, 2.2 + t * 0.014));
        t += stepSz;
        if (t > maxT) break;
    }
    return false;
}

// ===================================================================== HYBRID 3-BAND GPU FFT NORTH ATLANTIC + SHELTERED MIRROR FJORD SEA
vec4 sampleOceanCascade(vec2 xz, float shelter, float dist) {
    // Open foreground fjord bay has rolling North Atlantic swells; sheltered inner fjord calms smoothly to mirror glass!
    // Fade swell amplitude cleanly beyond 2.4km AND mix a rotated non-commensurate swell octave so ZERO horizon tiling stripes appear!
    float distSwellFade = 1.0 - smoothstep(2000.0, 5200.0, dist);
    float amp = mix(0.68, 0.09, shelter) * (0.14 + 0.86 * distSwellFade);
    float fadeChop = 1.0 - smoothstep(550.0, 3000.0, dist);
    float fadeCap  = 1.0 - smoothstep(220.0, 1300.0, dist);

    const mat2 ROT_S = mat2(0.80, -0.60, 0.60, 0.80);
    vec4 s0a = texture(uSea0, xz / 220.0);
    vec4 s0b = texture(uSea0, (ROT_S * xz) / 367.0 + vec2(0.31, -0.47));
    vec2 slope0b = vec2(s0b.g * 0.80 + s0b.b * 0.60, -s0b.g * 0.60 + s0b.b * 0.80);
    float h0 = s0a.r * 0.62 + s0b.r * 0.38;
    vec2 sl0 = s0a.gb * 0.62 + slope0b * 0.38;

    vec4 s1 = texture(uSea1, xz / 46.0);
    vec4 s2 = texture(uSea2, xz / 9.5);

    float h = (h0 * 0.65 + s1.r * 0.45 * fadeChop + s2.r * 0.30 * fadeCap) * amp;
    vec2 slope = (sl0 * 0.52 + s1.gb * 0.42 * fadeChop + s2.gb * 0.34 * fadeCap) * amp;
    float foam = max(s0a.a * 0.5, s1.a) * (1.0 - shelter) * distSwellFade;
    return vec4(h, slope.x, slope.y, foam);
}

bool marchSea(vec3 ro, vec3 rd, float maxT, out float hitT, out vec4 seaVal, out vec4 terrVal) {
    if (rd.y >= -1e-4 && ro.y > 4.0) return false;
    float tPlane = -ro.y / min(-1e-4, rd.y);
    if (tPlane <= 0.5 || tPlane >= maxT) return false;

    // Bracket actual displaced FFT wave height smoothly around y = 0
    float tLo = max(1.0, tPlane - 12.0 / max(0.08, -rd.y));
    float tHi = min(maxT, tPlane + 12.0 / max(0.08, -rd.y));
    float t = tLo;
    float dt = (tHi - tLo) / 14.0;
    float prevT = t;
    for (int i = 0; i < 15; i++) {
        vec3 p = ro + rd * t;
        vec4 td;
        evalTerrainHeight(p.xz, td);
        vec4 sv = sampleOceanCascade(p.xz, td.g, t);
        if (p.y <= sv.r) {
            float lo = prevT, hi = t;
            for (int b = 0; b < 6; b++) {
                float mid = 0.5 * (lo + hi);
                vec3 pm = ro + rd * mid;
                vec4 tm;
                evalTerrainHeight(pm.xz, tm);
                vec4 svm = sampleOceanCascade(pm.xz, tm.g, mid);
                if (pm.y <= svm.r) hi = mid;
                else lo = mid;
            }
            hitT = 0.5 * (lo + hi);
            vec3 hp = ro + rd * hitT;
            evalTerrainHeight(hp.xz, terrVal);
            seaVal = sampleOceanCascade(hp.xz, terrVal.g, hitT);
            return (terrVal.r < seaVal.r + 0.35);
        }
        prevT = t;
        t += dt;
    }
    return false;
}

vec3 shadeFjordSea(vec3 p, vec3 rd, float dist, vec4 seaVal, vec4 terrVal) {
    float depth = max(0.05, seaVal.r - terrVal.r);
    float shelter = terrVal.g;
    vec4 lData = sampleLight(p.xz);
    float sunVis = lData.r;
    float skyAO  = lData.g;

    vec3 N = normalize(vec3(-seaVal.g, 1.0, -seaVal.b));
    vec3 V = -rd;
    vec3 R = reflect(rd, N);
    if (R.y < 0.01) R = normalize(vec3(R.x, 0.015, R.z));

    // TRUE UN-DOUBLE-FOGGED RAYTRACED MIRROR REFLECTION of snow-streaked Lofoten peaks & blazing golden-violet sunset sky!
    vec3 reflCol;
    float rHitT;
    vec4 rData;
    if (marchTerrain(p + vec3(0.0, 0.5, 0.0), R, 5200.0, rHitT, rData)) {
        vec3 rp = p + R * rHitT;
        reflCol = shadeLofotenCore(rp, R, rHitT, rData, true);
        float rFog = 1.0 - exp(-rHitT * 0.00012);
        reflCol = mix(reflCol, FOG_COOL, sat(rFog) * 0.45);
    } else {
        reflCol = evalSkyWithClouds(R);
    }

    // Deep cold North Atlantic emerald-indigo water body + crystal-clear shallow rocky shelf tint near skerries!
    vec3 shallowTeal = vec3(0.025, 0.105, 0.115);
    vec3 deepArctic  = vec3(0.006, 0.024, 0.048);
    vec3 waterBody = mix(shallowTeal, deepArctic, 1.0 - exp(-depth * 0.16));

    // Subtle backlit wave-crest subsurface emerald scatter
    float sssWave = pow(max(0.0, dot(V, -uSunDir + N * 0.45)), 3.0) * smoothstep(0.05, 0.75, seaVal.r) * (1.0 - shelter);
    waterBody += vec3(0.02, 0.12, 0.10) * SUN_COL * sssWave * 0.14 * sunVis;
    vec3 refrCol = waterBody * (SUN_COL * sunVis * 0.24 + SKY_COL * skyAO * 0.65);

    // Delicate North Atlantic rocky shore-lap lace foam right around coastal skerries & headlands!
    float shoreZone = smoothstep(3.2, 0.15, depth);
    float foamNoise = fbm2(p.xz * 0.36 + vec2(uTime * 0.28, -uTime * 0.18), 4, 0.56);
    float shoreFoam = smoothstep(0.36, 0.76, shoreZone * (0.62 + 0.65 * foamNoise)) * smoothstep(0.95, 0.15, shelter * 0.75);
    float whitecap  = smoothstep(0.58, 0.92, seaVal.a + foamNoise * 0.28) * (1.0 - shelter) * 0.48;
    float foamMask  = sat(max(shoreFoam * 0.78, whitecap));
    vec3 foamCol    = vec3(0.86, 0.80, 0.78) * (SUN_COL * sunVis * 0.28 + SKY_COL * 0.52);

    // Physical water Fresnel
    float cosTheta = max(0.0, dot(N, V));
    float F = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);

    // Blazing molten golden sunset glitter path dancing across the FFT waves & glassy fjord!
    vec3 H = normalize(uSunDir + V);
    float specBroad = pow(max(0.0, dot(N, H)), mix(64.0, 220.0, shelter)) * 0.48;
    float specSharp = pow(max(0.0, dot(N, H)), mix(420.0, 950.0, shelter)) * 2.85;
    vec3 sunGlint = SUN_COL * (specBroad + specSharp) * sunVis;

    vec3 col = mix(refrCol, reflCol, clamp(F * 0.94 + 0.06, 0.0, 0.97)) + sunGlint;
    col = mix(col, foamCol, foamMask);
    return applyArcticSunsetAir(col, p, rd, dist);
}

void main() {
    vec2 pNdc = (uv + uSubpixel / uRes) * 2.0 - 1.0;
    vec3 rd = normalize(
        uCamFwd
        + uCamRight * (pNdc.x * uTanHalfFov * uAspect)
        + uCamUp    * (pNdc.y * uTanHalfFov)
    );

    float maxT = 18000.0;
    float tTerr = maxT;
    vec4 tData = vec4(0.0);
    bool hitTerr = marchTerrain(uCamPos, rd, maxT, tTerr, tData);

    float tSea = maxT;
    vec4 seaVal = vec4(0.0), seaTerr = vec4(0.0);
    bool hitSea = marchSea(uCamPos, rd, min(maxT, tTerr + 4.0), tSea, seaVal, seaTerr);

    vec3 col;
    float finalT = maxT;
    if (hitSea && tSea <= tTerr + 0.4) {
        finalT = tSea;
        col = shadeFjordSea(uCamPos + rd * tSea, rd, tSea, seaVal, seaTerr);
    } else if (hitTerr) {
        finalT = tTerr;
        col = shadeLofotenTerrain(uCamPos + rd * tTerr, rd, tTerr, tData);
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
