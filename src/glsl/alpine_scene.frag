#include "math.glsl"

// Wonder 3 v2: New Zealand Southern Alps / Swiss Alpine Glacial Basin (directly benchmarked to watershed/03-basin!)
// - Realistic 35..54 deg faceted snow-packed granite massif with micro-fracture snow clinging to rocky ledges & cirques!
// - Lush dark spruce forest foothills + sunny chartreuse-olive alpine meadow glades!
// - Crystal-turquoise glacial-flour lake & sparkling winding snowmelt creek with TRUE raytraced peak & cloud reflections!
// - Endless 22km misty blue layered snowy Southern Alps mountain ranges receding to the horizon!
in vec2 uv;
out vec4 frag;

layout(binding = 0) uniform sampler2D uTerrain;  // R=h, G=dWater, B=snowMask, A=forestMask
layout(binding = 1) uniform sampler2D uLight;    // R=sunShadow, G=skyAO, B=bounce, A=concavity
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

// Crisp clear-day Alpine sunlight (warm sunlit slopes + deep cool cobalt sky shadow fill!)
const vec3 SUN_COL    = vec3(4.25, 3.62, 2.80);
const vec3 SKY_COL    = vec3(0.28, 0.52, 0.94);
const vec3 BOUNCE_COL = vec3(0.48, 0.62, 0.72);
const vec3 FOG_COOL   = vec3(0.44, 0.63, 0.86);
const vec3 FOG_WARM   = vec3(0.88, 0.85, 0.80);

const mat3 CLEAVE1 = mat3( 0.98,  0.16,  0.00, -0.16,  0.98,  0.00,  0.00,  0.00,  1.00);
const mat3 CLEAVE2 = mat3( 0.95,  0.00, -0.31,  0.00,  1.00,  0.00,  0.31,  0.00,  0.95);
const mat3 CLEAVE3 = mat3( 0.80, -0.10,  0.59,  0.10,  0.99,  0.08, -0.59,  0.00,  0.80);

// ===================================================================== TERRAIN & 22KM ENDLESS SNOWY ALPINE RANGES
vec4 sampleTerrain(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uTerrain, clamp(tuv, 0.0003, 0.9997), 0.0);
}

vec4 sampleLight(vec2 xz) {
    vec2 tuv = xz / uWorldSize + 0.5;
    return textureLod(uLight, clamp(tuv, 0.0003, 0.9997), 0.0);
}

// Endless layered rocky & forested snow-dusted Southern Alps mountain chains receding 22km (ZERO smooth green pillows!)
float farAlpineH(vec2 xz) {
    vec2 wp = xz * 0.00034 + (vec2(fbm2(xz * 0.00018, 3, 0.5), fbm2(xz * 0.00018 + 6.4, 3, 0.5)) - 0.5) * 0.68;
    float r1 = ridged2(wp, 5, 0.57);
    float r2 = ridged2(xz * 0.00125 + vec2(3.4, -2.1), 5, 0.56);
    float r3 = ridged2(xz * 0.0038 + vec2(-5.2, 1.9), 4, 0.55);
    float env = fbm2(xz * 0.00018 + vec2(-2.1, 4.7), 3, 0.52);
    return 42.0 + 490.0 * pow(r1, 1.30) * (0.48 + 0.85 * env) + 125.0 * pow(r2, 1.40) + 38.0 * r3;
}

float evalTerrainHeight(vec2 xz, out vec4 tData) {
    float edgeDist = max(abs(xz.x), abs(xz.y));
    if (edgeDist < uWorldSize * 0.488) {
        tData = sampleTerrain(xz);
        float blend = smoothstep(uWorldSize * 0.415, uWorldSize * 0.488, edgeDist);
        if (blend > 0.0) {
            float fh = farAlpineH(xz);
            float fm = smoothstep(0.24, 0.56, fbm2(xz * 0.0022, 4, 0.56));
            tData.r = mix(tData.r, fh, blend);
            tData.g = mix(tData.g, 180.0, blend);
            tData.b = mix(tData.b, smoothstep(265.0, 420.0, fh), blend);
            tData.a = mix(tData.a, fm, blend);
        }
        return tData.r;
    } else {
        float fh = farAlpineH(xz);
        float fm = smoothstep(0.22, 0.54, fbm2(xz * 0.0022, 4, 0.56));
        tData = vec4(fh, 200.0, smoothstep(265.0, 420.0, fh), fm);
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

// Natural dappled fair-weather cumulus shadows drifting over distant valleys & foothills!
float evalCloudShadow(vec3 p) {
    vec2 sp = p.xz + uSunDir.xz * ((650.0 - p.y) / max(0.15, uSunDir.y));
    vec2 cp = sp * 0.00048 + vec2(uTime * 0.005, -uTime * 0.002);
    float c = fbm2(cp, 4, 0.54);
    float heroClear = smoothstep(480.0, 1150.0, length(p.xz - vec2(120.0, -40.0)));
    float shad = smoothstep(0.56, 0.76, c) * heroClear;
    return 1.0 - shad * 0.54;
}

// ===================================================================== CRISP ALPINE DAYLIGHT SKY + CUMULUS REFLECTIONS
vec3 evalClearSky(vec3 rd) {
    float elev = max(0.0, rd.y);
    float s = max(0.0, dot(rd, uSunDir));

    vec3 zenith  = vec3(0.055, 0.185, 0.485);
    vec3 midSky  = vec3(0.245, 0.485, 0.820);
    vec3 horizon = vec3(0.76, 0.84, 0.94);

    vec3 col = mix(horizon, midSky, 1.0 - exp(-elev * 5.2));
    col = mix(col, zenith, 1.0 - exp(-elev * 1.9));
    col += vec3(1.0, 0.90, 0.72) * (0.08 * pow(s, 6.0) + 0.35 * pow(s, 48.0) + 1.8 * pow(s, 420.0));
    col += vec3(24.0, 21.0, 16.0) * smoothstep(0.99974, 0.99993, s);
    return col;
}

vec3 evalSkyWithClouds(vec3 rd) {
    vec3 sky = evalClearSky(rd);
    if (rd.y <= 0.004) return sky;
    float s = max(0.0, dot(rd, uSunDir));

    // Bright puffy fair-weather alpine cumulus reflected crisply in the turquoise glacial lake!
    vec2 pLo = rd.xz * (2400.0 / (rd.y + 0.14)) + vec2(uTime * 16.0, -uTime * 7.0);
    float c1 = fbm2(pLo * 0.00058, 5, 0.56);
    float c2 = fbm2(pLo * 0.00155 + vec2(3.7, -5.1), 4, 0.55);
    float cum = smoothstep(0.49, 0.76, c1 * 0.72 + c2 * 0.28)
              * smoothstep(0.02, 0.16, rd.y) * (1.0 - smoothstep(0.65, 0.96, rd.y));
    float shade = smoothstep(0.42, 0.80, fbm2((pLo + uSunDir.xz * 240.0) * 0.00058, 3, 0.54));
    vec3 cloudCol = mix(vec3(1.60, 1.60, 1.62), vec3(0.56, 0.64, 0.78), shade * 0.52);
    cloudCol += vec3(0.30, 0.26, 0.18) * pow(s, 3.0);
    sky = mix(sky, cloudCol, cum * 0.84);
    return sky;
}

vec3 applyAlpineAir(vec3 col, vec3 pos, vec3 rd, float dist) {
    float s = max(0.0, dot(rd, uSunDir));
    float avgY = max(0.0, 0.5 * (pos.y + uCamPos.y));
    float density = 0.000095 * exp(-avgY * 0.0014) + 0.000024;
    float fogAmt = 1.0 - exp(-dist * density);

    vec3 fogCol = mix(FOG_COOL, FOG_WARM, pow(s, 3.5) * 0.36);
    fogCol = mix(fogCol, evalClearSky(normalize(vec3(rd.x, max(0.015, rd.y), rd.z))), smoothstep(3800.0, 15000.0, dist) * 0.68);
    return mix(col, fogCol, sat(fogAmt));
}

// ===================================================================== SHADE ALPINE GRANITE, MICRO-CREVICE SNOW & LUSH MEADOWS
vec3 shadeAlpineCore(vec3 p, vec3 rd, float dist, vec4 tData, bool isRefl) {
    vec3 N = calcTerrainNormal(p.xz, dist);
    vec4 lData = sampleLight(p.xz);
    float edgeFade = 1.0 - smoothstep(uWorldSize * 0.415, uWorldSize * 0.488, max(abs(p.x), abs(p.z)));
    float sunVis = mix(sat(dot(N, uSunDir) * 1.35), lData.r, edgeFade);
    sunVis *= evalCloudShadow(p);
    float skyAO  = mix(0.78, lData.g, edgeFade);
    float bounce = mix(0.28, lData.b, edgeFade);
    float concav = lData.a * edgeFade;

    float cliffMask = smoothstep(0.84, 0.40, N.y);

    // 1. TRI-SCALE 3D FRACTURED ALPINE GRANITE ROCK VOLUME (drives BOTH crisp facets AND natural crevice snow-dusting!)
    vec4 vMacro = sampleRockVol(p, CLEAVE1, vec3(92.0, 78.0, 92.0));
    vec4 vMid   = sampleRockVol(p + vec3(19.0, 41.0, 73.0), CLEAVE2, vec3(24.0, 20.0, 24.0));
    vec4 vFine  = sampleRockVol(p - vec3(11.0, 7.0, 19.0), CLEAVE3, vec3(7.0, 6.2, 7.0));

    float fMid   = 1.0 - smoothstep(1400.0, 5200.0, dist);
    float fFine  = 1.0 - smoothstep(450.0, 2000.0, dist);
    float fMicro = isRefl ? 0.0 : (1.0 - smoothstep(160.0, 750.0, dist));

    vec3 rockSlope = vMacro.xyz * 0.36 + vMid.xyz * 0.48 * fMid + vFine.xyz * 0.44 * fFine;
    if (fMicro > 0.01) {
        vec3 g1 = noised2(p.xz * 1.4 + vec2(p.y * 0.9, -p.y * 0.7));
        vec3 g2 = noised2(p.xz * 4.5 - vec2(p.y * 2.5, p.y * 1.8));
        rockSlope += vec3(g1.y * 0.22 + g2.y * 0.10, (g1.x - 0.5) * 0.14, g1.z * 0.22 + g2.z * 0.10) * fMicro;
    }
    rockSlope -= N * dot(rockSlope, N);

    // Fractured rock normal BEFORE snow smoothing (used so snow collects on upward-facing micro-ledges & crevices!)
    vec3 rockN = normalize(N + rockSlope * (0.42 + 0.56 * cliffMask) * inversesqrt(1.0 + 0.55 * dot(rockSlope, rockSlope)));
    float cavity = mix(0.46, 1.18, clamp(vMacro.w * 0.35 + vMid.w * 0.38 + vFine.w * 0.27, 0.0, 1.0));

    // 2. BIOME LAYERING: Dark Glacial Granite + Warm Sun-Weathered Gneiss + Lush Emerald Alpine Meadows & Deep Pine Floor!
    float rockVar  = fbm2(p.xz * 0.010, 4, 0.54);
    float microTex = fbm2(p.xz * 0.20, 4, 0.55);

    vec3 darkGranite = vec3(0.095, 0.100, 0.112);
    vec3 warmGranite = vec3(0.285, 0.265, 0.235);  // Sunlit pale warm buff-grey Alpine granite (like watershed/03-basin!)
    vec3 screeTan    = vec3(0.360, 0.325, 0.275);
    vec3 rockCol = mix(darkGranite, warmGranite, sat(rockVar * 0.65 + (1.0 - cliffMask) * 0.35));
    rockCol = mix(rockCol, screeTan, smoothstep(0.54, 0.84, rockVar) * smoothstep(380.0, 90.0, p.y) * 0.56);
    rockCol *= cavity;

    // Lush sunlit chartreuse-olive alpine meadow grass vs deep dark-emerald pine forest carpet!
    float grassAlt   = 1.0 - smoothstep(235.0, 385.0, p.y + (rockVar - 0.5) * 75.0);
    float grassSlope = smoothstep(0.48, 0.78, rockN.y);
    float shoreStrip = smoothstep(2.0, 14.0, tData.g);
    float grassMask  = sat(grassAlt * grassSlope * shoreStrip);

    // Rich dark spruce canopy speckle on distant forested foothills (seamless match to 367k 3D spruce trees!)
    float farCanopy = fbm2(p.xz * 0.085, 4, 0.58);
    vec3 sunnyMeadow = mix(vec3(0.095, 0.148, 0.030), vec3(0.165, 0.205, 0.044), microTex);
    vec3 forestFloor = mix(vec3(0.010, 0.032, 0.014), vec3(0.028, 0.056, 0.020), farCanopy);
    vec3 vegCol = mix(sunnyMeadow, forestFloor, smoothstep(0.28, 0.62, tData.a));
    // Subtle pine-canopy normal roughness on distant forested slopes so they never look smooth!
    float farTreeRough = (1.0 - edgeFade) * smoothstep(0.32, 0.65, tData.a) * grassMask;
    rockSlope += vec3((farCanopy - 0.5) * 0.55, 0.0, (microTex - 0.5) * 0.55) * farTreeRough;

    // Wet glacial shingle beach rim around the turquoise tarn
    float shingleMask = (1.0 - smoothstep(1.0, 15.0, tData.g)) * smoothstep(0.42, 0.82, N.y);
    vec3 shingleCol = mix(vec3(0.18, 0.19, 0.20), vec3(0.34, 0.33, 0.30), microTex) * mix(0.58, 1.0, smoothstep(0.0, 4.0, p.y));

    vec3 albedo = mix(rockCol, vegCol, grassMask * 0.96);
    albedo = mix(albedo, shingleCol, shingleMask * 0.88);

    // 3. ULTRA-REALISTIC FRACTURED MICRO-LEDGE & CIRQUE SNOW (ZERO smooth vertical zebra stripes!)
    float snowLine = 275.0 + (rockVar - 0.5) * 85.0 - concav * 55.0 - max(0.0, -dot(N.xz, uSunDir.xz)) * 45.0;
    float altFrac  = smoothstep(snowLine - 35.0, snowLine + 115.0, p.y);
    float ledgeCatch = smoothstep(0.46, 0.78, rockN.y + concav * 0.18 + (1.0 - vMid.w) * 0.16);
    float cragDust   = smoothstep(0.38, 0.68, rockN.y + (1.0 - vFine.w) * 0.22) * smoothstep(320.0, 460.0, p.y) * 0.72;
    float snowMask   = sat(max(altFrac * ledgeCatch, cragDust));
    snowMask = smoothstep(0.18, 0.74, snowMask + (microTex - 0.5) * 0.26);

    vec3 detailN = normalize(mix(rockN, N, snowMask * 0.72));
    detailN = normalize(mix(detailN, N, grassMask * (0.48 - 0.35 * farTreeRough)));

    vec3 snowAlbedo = mix(vec3(0.76, 0.83, 0.92), vec3(0.94, 0.96, 0.98), smoothstep(0.25, 0.85, snowMask));
    albedo = mix(albedo, snowAlbedo, snowMask);
    float rough = mix(mix(0.76, 0.90, grassMask), 0.36, snowMask);

    skyAO *= mix(1.0, cavity, 0.56 * (1.0 - snowMask * 0.65));

    // 4. PHYSICAL PBR LIGHTING (Crisp Warm Alpine Sun + Deep Cobalt Sky Fill + Snow Sparkle!)
    vec3 V = -rd;
    vec3 H = normalize(uSunDir + V);
    float ndl = max(0.0, dot(detailN, uSunDir));
    float ndv = max(0.002, dot(detailN, V));
    float ndh = max(0.0, dot(detailN, H));
    float vdh = max(0.0, dot(V, H));

    float a2 = max(0.004, rough * rough * rough * rough);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-6);
    float F = 0.036 + 0.964 * pow(1.0 - vdh, 5.0);
    float G = 1.0 / (max(ndl, 0.08) * max(ndv, 0.08) * 3.8 + 0.25);
    vec3 sunSpec = SUN_COL * D * F * G * ndl * sunVis * mix(0.32, 0.48, snowMask);

    vec3 diffSun    = albedo * SUN_COL * ndl * sunVis * 0.98;
    vec3 diffSky    = albedo * SKY_COL * (0.34 + 0.66 * max(0.0, detailN.y)) * skyAO * mix(0.60, 0.84, snowMask);
    vec3 diffBounce = albedo * BOUNCE_COL * bounce * (0.45 + 0.55 * (1.0 - max(0.0, detailN.y))) * 0.26;

    return diffSun + diffSky + diffBounce + sunSpec;
}

vec3 shadeAlpineTerrain(vec3 p, vec3 rd, float dist, vec4 tData) {
    return applyAlpineAir(shadeAlpineCore(p, rd, dist, tData, false), p, rd, dist);
}

// ===================================================================== TERRAIN RAY MARCH
bool marchTerrain(vec3 ro, vec3 rd, float maxT, out float hitT, out vec4 hitData) {
    float t = 1.5;
    float prevT = t;
    for (int i = 0; i < 480; i++) {
        vec3 p = ro + rd * t;
        if (p.y > 950.0 && rd.y > 0.0) return false;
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
        float minStep = 0.24 + t * 0.0022;
        float stepSz = max(minStep, min(diff * 0.36, 3.2 + t * 0.018));
        t += stepSz;
        if (t > maxT) break;
    }
    return false;
}

// ===================================================================== JEWEL EMERALD-TURQUOISE GLACIAL LAKE & SNOWMELT STREAM
vec3 shadeGlacialWater(vec3 p, vec3 rd, float dist, vec4 tData) {
    float bedH = min(-0.08, tData.r);
    float depth = max(0.08, -bedH);
    vec4 lData = sampleLight(p.xz);
    float sunVis = lData.r * evalCloudShadow(p);
    float skyAO  = lData.g;

    float fade = 1.0 - smoothstep(450.0, 2600.0, dist);
    vec3 w1 = noised2(p.xz * 0.24 + vec2(uTime * 0.50, uTime * 0.30));
    vec3 w2 = noised2(p.xz * 0.68 - vec2(uTime * 0.80, -uTime * 0.48));
    vec3 w3 = noised2(p.xz * 1.95 + vec2(uTime * 1.25, uTime * 0.68));
    vec2 grad = (w1.yz * 0.010 + w2.yz * 0.006 + w3.yz * 0.0035) * (0.26 + 0.74 * fade);
    vec3 N = normalize(vec3(-grad.x, 1.0, -grad.y));

    vec3 V = -rd;
    vec3 R = reflect(rd, N);
    if (R.y < 0.01) R = normalize(vec3(R.x, 0.015, R.z));

    vec3 reflCol;
    float rHitT;
    vec4 rData;
    if (marchTerrain(p + vec3(0.0, 0.4, 0.0), R, 4800.0, rHitT, rData)) {
        vec3 rp = p + R * rHitT;
        reflCol = shadeAlpineCore(rp, R, rHitT, rData, true);
        float rFog = 1.0 - exp(-rHitT * 0.00010);
        reflCol = mix(reflCol, FOG_COOL, sat(rFog) * 0.50);
    } else {
        reflCol = evalSkyWithClouds(R);
    }

    // Rich deep jewel-teal glacial lake matching watershed/03-basin (luminous turquoise rim -> deep sapphire-teal center!)
    vec3 shallowTurq  = vec3(0.042, 0.245, 0.265);
    vec3 deepSapphire = vec3(0.007, 0.068, 0.112);
    float dFrac = 1.0 - exp(-depth * 0.22);
    vec3 waterBody = mix(shallowTurq, deepSapphire, dFrac);

    float shoreTrans = exp(-depth * 0.65);
    vec3 siltBed = vec3(0.18, 0.23, 0.22) * (0.65 + 0.35 * fbm2(p.xz * 0.65, 3, 0.54));
    vec3 refrCol = mix(waterBody, siltBed, shoreTrans * 0.65);
    refrCol *= (SUN_COL * sunVis * 0.30 + SKY_COL * skyAO * 0.50);

    // Sparkling glacier-melt whitewater ripples in the narrow winding snowmelt creek
    float isCreek = smoothstep(-16.0, -2.5, tData.g) * smoothstep(2.5, 1.2, depth);
    float foam = smoothstep(0.45, 0.80, fbm2(p.xz * 0.52 + vec2(0.0, -uTime * 2.5), 4, 0.55)) * isCreek;
    refrCol = mix(refrCol, vec3(0.92, 0.95, 0.98) * (SUN_COL * sunVis * 0.34 + SKY_COL * 0.48), foam * 0.78);

    float cosTheta = max(0.0, dot(N, V));
    float F = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);

    vec3 H = normalize(uSunDir + V);
    float spec = pow(max(0.0, dot(N, H)), 380.0) * sunVis;
    vec3 sunGlint = SUN_COL * spec * 1.45;

    // Rich realistic reflection blend so fluffy white clouds & peak mirror crisply in the dark jewel-teal tarn!
    vec3 col = mix(refrCol, reflCol, clamp(F * 0.92 + 0.16, 0.0, 0.95)) + sunGlint;
    return applyAlpineAir(col, p, rd, dist);
}

void main() {
    vec2 pNdc = (uv + uSubpixel / uRes) * 2.0 - 1.0;
    vec3 rd = normalize(
        uCamFwd
        + uCamRight * (pNdc.x * uTanHalfFov * uAspect)
        + uCamUp    * (pNdc.y * uTanHalfFov)
    );

    float maxT = 22000.0;
    float tTerr = maxT;
    vec4 tData = vec4(0.0);
    bool hitTerr = marchTerrain(uCamPos, rd, maxT, tTerr, tData);

    bool hitWater = false;
    float tWater = maxT;
    vec4 wData = vec4(0.0);
    if (rd.y < -1e-4 && uCamPos.y > 0.0) {
        float tw = -uCamPos.y / rd.y;
        if (tw > 1.0 && tw < tTerr && tw < uWorldSize * 0.48) {
            vec3 wp = uCamPos + rd * tw;
            float wh = evalTerrainHeight(wp.xz, wData);
            if (wh <= 0.02 && wData.g < 0.5) {
                hitWater = true;
                tWater = tw;
            }
        }
    }

    vec3 col;
    float finalT = maxT;
    if (hitWater) {
        finalT = tWater;
        col = shadeGlacialWater(uCamPos + rd * tWater, rd, tWater, wData);
    } else if (hitTerr) {
        finalT = tTerr;
        col = shadeAlpineTerrain(uCamPos + rd * tTerr, rd, tTerr, tData);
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
