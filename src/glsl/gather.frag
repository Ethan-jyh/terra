in vec2 uv;
out vec4 frag;
uniform sampler2D subImg;
uniform float weight;
void main() {
    vec3 c = max(vec3(0.0), texture(subImg, uv).rgb);
    frag = vec4(c * weight, weight);
}
