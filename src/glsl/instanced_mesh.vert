// Hardware-instanced 3D procedural foliage & boulder vertex shader.
// Matches the fullscreen raymarcher's exact camera basis, subpixel jitter, and perspective depth mapping!
layout(location = 0) in vec3 inPos;      // local mesh vertex position
layout(location = 1) in vec3 inNorm;     // local mesh vertex normal
layout(location = 2) in vec3 inCol;      // local vertex tint / AO / bark-vs-leaf flag
// Per-instance attributes (divisor = 1)
layout(location = 3) in vec4 iPosScale;  // xyz = world root position, w = uniform scale
layout(location = 4) in vec4 iRotTint;   // x = yaw rad, y = pitch/lean rad, z = color variant (0..1), w = mesh subtype

uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;
uniform vec2 uSubpixel;
uniform vec2 uRes;
uniform float uZNear;
uniform float uZFar;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec3 vLocalCol;
out float vVariant;
out float vSubtype;
out float vDist;

void main() {
    float yaw = iRotTint.x;
    float tilt = iRotTint.y;
    float cy = cos(yaw), sy = sin(yaw);
    float ct = cos(tilt), st = sin(tilt);

    // Slight natural lean + yaw rotation
    vec3 p1 = vec3(inPos.x, inPos.y * ct - inPos.z * st, inPos.y * st + inPos.z * ct);
    vec3 n1 = vec3(inNorm.x, inNorm.y * ct - inNorm.z * st, inNorm.y * st + inNorm.z * ct);

    vec3 pW = vec3(p1.x * cy + p1.z * sy, p1.y, -p1.x * sy + p1.z * cy) * iPosScale.w + iPosScale.xyz;
    vec3 nW = normalize(vec3(n1.x * cy + n1.z * sy, n1.y, -n1.x * sy + n1.z * cy));

    vec3 rel = pW - uCamPos;
    float cx = dot(rel, uCamRight);
    float cyEye = dot(rel, uCamUp);
    float cz = dot(rel, uCamFwd);

    // Exact match to raymarcher pNdc = (uv + uSubpixel / uRes) * 2 - 1
    vec2 subShift = (uSubpixel / uRes) * 2.0;
    float ndcX = cx / (uTanHalfFov * uAspect) - subShift.x * cz;
    float ndcY = cyEye / uTanHalfFov - subShift.y * cz;
    float ndcZ = ((uZFar + uZNear) * cz - 2.0 * uZFar * uZNear) / (uZFar - uZNear);

    gl_Position = vec4(ndcX, ndcY, ndcZ, cz);
    vWorldPos = pW;
    vWorldNorm = nW;
    vLocalCol = inCol;
    vVariant = iRotTint.z;
    vSubtype = iRotTint.w;
    vDist = length(rel);
}
