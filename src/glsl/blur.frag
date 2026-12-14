in vec2 uv;
out vec4 frag;
uniform sampler2D level;
uniform int first;

vec3 safeSample(vec2 p) {
    vec3 c = max(vec3(0.0), texture(level, p).rgb);
    if (first == 1) {
        // Soft physical highlight extraction so incandescent lava & sun glints bloom without fogging midtones
        float m = max(c.r, max(c.g, c.b));
        float knee = smoothstep(0.95, 2.4, m);
        c *= knee / (1.0 + 0.14 * m);
    }
    return c;
}

void main() {
    vec2 px = 1.0 / vec2(textureSize(level, 0));
    vec3 s = safeSample(uv) * 0.25;
    s += (safeSample(uv + px * vec2( 1.0,  1.0)) + safeSample(uv + px * vec2(-1.0,  1.0)) +
          safeSample(uv + px * vec2( 1.0, -1.0)) + safeSample(uv + px * vec2(-1.0, -1.0))) * 0.125;
    s += (safeSample(uv + px * vec2( 2.0,  0.0)) + safeSample(uv + px * vec2(-2.0,  0.0)) +
          safeSample(uv + px * vec2( 0.0,  2.0)) + safeSample(uv + px * vec2( 0.0, -2.0))) * 0.0625;
    frag = vec4(s, 1.0);
}
