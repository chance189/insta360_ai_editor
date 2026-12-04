#version 440
// Live 360 view of an Insta360 recording, straight from the camera's two fisheye lenses.
// Same camera math as tools/reframer/camera.py (R = Ry * Rx * Rz, d_world = R * d_cam), so what you
// frame here is what the exporter renders.
layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    float yaw;        // degrees, + looks right
    float pitch;      // degrees, + looks up
    float roll;       // degrees
    float fov;        // horizontal field of view, degrees
    float aspect;     // view width / height
    float edge;       // angle from the lens axis at the circle's edge, degrees
    float sideBySide; // 1: one texture with both lenses (LRV), 0: one texture per lens (.insv)
    vec4 lensFront;   // circle centre x, y and radius x, y in that lens's texture coordinates
    vec4 lensBack;
    mat4 stab;        // stabilized view -> lens frame, per video frame (identity when off)
};
layout(binding = 1) uniform sampler2D front;
layout(binding = 2) uniform sampler2D back;

mat3 rotation(float y, float p, float r) {
    float cy = cos(radians(y)), sy = sin(radians(y));
    float cp = cos(radians(p)), sp = sin(radians(p));
    float cr = cos(radians(r)), sr = sin(radians(r));
    // rows as in camera.py; GLSL constructors take columns, hence the transpose
    mat3 ry = transpose(mat3(cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy));
    mat3 rx = transpose(mat3(1.0, 0.0, 0.0, 0.0, cp, sp, 0.0, -sp, cp));
    mat3 rz = transpose(mat3(cr, sr, 0.0, -sr, cr, 0.0, 0.0, 0.0, 1.0));
    return ry * rx * rz;
}

// equidistant fisheye: angle from the axis maps linearly to distance from the circle centre
vec3 lensSample(sampler2D tex, vec4 c, vec3 l, float lo, float hi) {
    float t = acos(clamp(l.z, -1.0, 1.0)) / radians(edge);
    float ph = atan(l.y, l.x);
    vec2 uv = c.xy + vec2(cos(ph) * c.z, -sin(ph) * c.w) * t;
    return texture(tex, vec2(clamp(uv.x, lo, hi), clamp(uv.y, 0.0, 1.0))).rgb;
}

void main() {
    float th = tan(radians(fov) * 0.5);
    vec2 n = vec2(qt_TexCoord0.x * 2.0 - 1.0, 1.0 - qt_TexCoord0.y * 2.0);
    // where you're looking in the stabilized world, then into the lens frame for this video frame
    vec3 w = mat3(stab) * (rotation(yaw, pitch, roll) * normalize(vec3(n.x * th, n.y * th / aspect, 1.0)));
    // front lens looks at yaw 0, back lens at 180; feather the seam over 85-95 degrees off-axis
    float tf = degrees(acos(clamp(w.z, -1.0, 1.0)));
    float wf = clamp((95.0 - tf) / 10.0, 0.0, 1.0);
    float half_ = sideBySide > 0.5 ? 0.5 : 0.0;
    vec3 a = wf > 0.0 ? lensSample(front, lensFront, w, half_, 1.0) : vec3(0.0);
    vec3 b = wf < 1.0 ? lensSample(back, lensBack, vec3(-w.x, w.y, -w.z), 0.0, 1.0 - half_) : vec3(0.0);
    fragColor = vec4(mix(b, a, wf), 1.0) * qt_Opacity;
}
