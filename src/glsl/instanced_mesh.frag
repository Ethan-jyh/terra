#include "math.glsl"

// Physically shaded 3D instanced foliage (desert juniper, riverbank tamarisk, alpine pine) & sandstone boulders.
// Shares exact sun, sky, baked shadow/AO/radiosity, and aerial perspective with the raymarched terrain!
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec3 vLocalCol;   // r=AO/cavity, g=foliageMask(1=leaf,0=rock/bark), b=heightFrac(0..1)
in float vVariant;
in float vSubtype;   // 0=desert juniper/sagebrush, 1=riverbank tamarisk/cottonwood, 2=fallen red-sandstone boulder
in float vDist;

out vec4 frag;

layout(binding = 1) uniform sampler2D uLight; // R=sunShadow, G=skyAO, B=terracottaBounce, A=riverDist

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunCol;
uniform vec3 uSkyCol;
uniform vec3 uBounceCol;
uniform vec3 uFogCool;
uniform vec3 uFogWarm;
uniform float uWorldSize;
uniform float uFogDensity;

void main() {
    vec3 N = normalize(vWorldNorm);
    vec3 rd = normalize(vWorldPos - uCamPos);
    vec3 V = -rd;

    vec2 luv = clamp(vWorldPos.xz / uWorldSize + 0.5, 0.0005, 0.9995);
    vec4 lData = textureLod(uLight, luv, 0.0);
    float sunVis   = lData.r;
    float skyAO    = lData.g * mix(0.48, 1.0, vLocalCol.r);
    float bounce   = lData.b;

    float leafMask = vLocalCol.g;
    float hFrac    = vLocalCol.b;

    // Fine 3D micro-variation so no two instanced shrubs or boulders ever look identical
    float microN = fbm3(vWorldPos * 1.4, 2);
    N = normalize(N + (vec3(microN, fbm3(vWorldPos * 1.4 + 7.3, 2), fbm3(vWorldPos * 1.4 + 19.1, 2)) - 0.5) * 0.45);

    vec3 albedo;
    float rough = 0.84;
    float sssAmt = 0.0;

    if (vSubtype < 0.5) {
        // Desert Sagebrush & Scrub Juniper (authentic dusty silvery-olive Arizona desert tone, never bright green!)
        vec3 bark = vec3(0.11, 0.088, 0.068);
        vec3 sage = mix(vec3(0.068, 0.078, 0.048), vec3(0.112, 0.114, 0.068), vVariant);
        vec3 sunTip = vec3(0.140, 0.132, 0.082);
        vec3 leaf = mix(sage, sunTip, hFrac * 0.55) * (0.72 + 0.56 * microN);
        albedo = mix(bark, leaf, leafMask);
        rough = 0.88;
        sssAmt = 0.24 * leafMask;
    } else if (vSubtype < 1.5) {
        // Riverbank Tamarisk & Willow Oasis (natural muted dusty emerald-olive green along Colorado sandbars)
        vec3 bark = vec3(0.10, 0.08, 0.06);
        vec3 oasis = mix(vec3(0.048, 0.092, 0.038), vec3(0.108, 0.128, 0.048), vVariant);
        vec3 leaf = oasis * (0.68 + 0.64 * microN) * (0.75 + 0.35 * hFrac);
        albedo = mix(bark, leaf, leafMask);
        rough = 0.86;
        sssAmt = 0.32 * leafMask;
    } else if (vSubtype < 2.5) {
        // Fallen Fractured Navajo Red-Sandstone Boulder (matching canyon wall terracotta-ochre strata!)
        vec3 rockA = vec3(0.36, 0.165, 0.095);
        vec3 rockB = vec3(0.48, 0.295, 0.185);
        vec3 rockC = vec3(0.24, 0.110, 0.070);
        albedo = mix(rockA, rockB, vVariant);
        albedo = mix(albedo, rockC, smoothstep(0.55, 0.85, microN) * 0.45);
        albedo *= mix(0.65, 1.15, vLocalCol.r);
        rough = 0.78;
    } else if (vSubtype < 3.5) {
        // Subtype 3: Zhangjiajie Subtropical Cliffside Pine & Evergreen Canopy (rich deep jade-emerald pine + warm sunlit crowns!)
        vec3 bark = vec3(0.085, 0.062, 0.048);
        vec3 pineDeep = vec3(0.022, 0.056, 0.024);
        vec3 pineLush = vec3(0.052, 0.108, 0.036);
        vec3 pineWarm = vec3(0.098, 0.142, 0.044);
        vec3 leaf = mix(pineDeep, pineLush, vVariant);
        leaf = mix(leaf, pineWarm, smoothstep(0.45, 0.95, hFrac) * (0.45 + 0.55 * vVariant));
        leaf *= (0.68 + 0.64 * microN);
        albedo = mix(bark, leaf, leafMask);
        rough = 0.86;
        sssAmt = 0.42 * leafMask;
    } else if (vSubtype < 4.5) {
        // Subtype 4: Alpine / Milford Sound Temperate Rainforest Spruce & Fir Conifer (deep dark pine-green to mossy forest-olive)
        vec3 bark = vec3(0.075, 0.055, 0.042);
        vec3 firDark = vec3(0.015, 0.044, 0.022);
        vec3 firMid  = vec3(0.036, 0.082, 0.032);
        vec3 firTip  = vec3(0.072, 0.118, 0.038);
        vec3 leaf = mix(firDark, firMid, vVariant);
        leaf = mix(leaf, firTip, smoothstep(0.55, 0.98, hFrac) * 0.65);
        leaf *= (0.66 + 0.68 * microN);
        albedo = mix(bark, leaf, leafMask);
        rough = 0.86;
        sssAmt = 0.34 * leafMask;
    } else if (vSubtype < 5.5) {
        // Subtype 5: Weathered Alpine Glacial Granite & Lichen-Speckled Boulder
        vec3 granA = vec3(0.20, 0.21, 0.22);
        vec3 granB = vec3(0.32, 0.31, 0.29);
        vec3 granC = vec3(0.11, 0.12, 0.13);
        albedo = mix(granA, granB, vVariant);
        albedo = mix(albedo, granC, smoothstep(0.54, 0.86, microN) * 0.48);
        albedo *= mix(0.62, 1.16, vLocalCol.r);
        rough = 0.78;
    } else {
        // Subtype 6: Wet Dark Arctic Gabbro / Lofoten Coastal Intertidal Granite Boulder (authentic dark basalt/gneiss!)
        vec3 gabA = vec3(0.032, 0.036, 0.044);
        vec3 gabB = vec3(0.082, 0.084, 0.090);
        vec3 gabC = vec3(0.018, 0.020, 0.024);
        albedo = mix(gabA, gabB, vVariant);
        albedo = mix(albedo, gabC, smoothstep(0.52, 0.85, microN) * 0.55);
        albedo *= mix(0.60, 1.12, vLocalCol.r);
        rough = 0.36;
    }

    float ndl = max(0.0, dot(N, uSunDir));
    // Backlit leaf subsurface translucency
    float sss = pow(max(0.0, dot(V, -uSunDir)), 2.5) * sssAmt * sunVis * (0.4 + 0.6 * hFrac);

    vec3 diffSun    = albedo * uSunCol * (ndl * sunVis + sss * 0.85);
    vec3 diffSky    = albedo * uSkyCol * (0.35 + 0.65 * max(0.0, N.y)) * skyAO * 0.78;
    vec3 diffBounce = albedo * uBounceCol * bounce * (0.55 + 0.45 * (1.0 - max(0.0, N.y))) * skyAO;

    // Subtle specular sheen on rocks & waxy desert juniper needles
    vec3 H = normalize(uSunDir + V);
    float spec = pow(max(0.0, dot(N, H)), mix(14.0, 28.0, 1.0 - rough)) * ndl * sunVis * 0.09;

    vec3 col = diffSun + diffSky + diffBounce + uSunCol * spec;

    // Match exact aerial perspective fog from terrain fragment shader
    float s = max(0.0, dot(rd, uSunDir));
    float avgY = max(0.0, 0.5 * (vWorldPos.y + uCamPos.y));
    float density = uFogDensity * exp(-avgY * 0.0022) + uFogDensity * 0.22;
    float fogAmt = 1.0 - exp(-vDist * density);
    vec3 fogCol = mix(uFogCool, uFogWarm, pow(s, 3.0) * 0.80);
    col = mix(col, fogCol, sat(fogAmt));

    frag = vec4(max(vec3(0.0), col), 1.0);
}
