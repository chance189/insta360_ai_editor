"""GPU reframing engine (OpenGL 3.3 through moderngl).

Takes planar YUV frames of an equirect source, renders a rectilinear view per frame with
Catmull-Rom bicubic sampling straight from the source planes (no RGB round trip), and returns
planar 16-bit YUV 4:2:2 for the ProRes encoder, or 4:2:0 for drafts.
"""
import sys
import numpy as np
import moderngl

import camera

VERT = """
#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

FRAG = """
#version 330
uniform sampler2D src;
uniform ivec2 srcSize;
uniform vec2 outSize;
uniform mat3 R;
uniform vec2 tanHalf;
uniform float dist;     // 0 = rectilinear, 1 = stereographic (tiny planet)
uniform float weight;   // contribution of this pass (motion blur accumulates several)
uniform int ss;         // supersampling grid (1 or 2) for wide / planet views
out float frag;
const float PI = 3.14159265358979323846;

float px(int x, int y) {
    x = ((x % srcSize.x) + srcSize.x) % srcSize.x;   // longitude wraps
    y = clamp(y, 0, srcSize.y - 1);
    return texelFetch(src, ivec2(x, y), 0).r;
}

vec4 cr(float t) {   // Catmull-Rom weights for taps -1, 0, 1, 2
    float t2 = t * t, t3 = t2 * t;
    return vec4(-0.5 * t3 + t2 - 0.5 * t,
                 1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                 0.5 * t3 - 0.5 * t2);
}

float sampleAt(vec2 fc) {
    // fc.y counts down from the first row we read back, so it is the image row from the top.
    vec2 n = vec2(fc.x / outSize.x * 2.0 - 1.0, 1.0 - fc.y / outSize.y * 2.0);
    vec3 d = vec3(n.x * tanHalf.x, n.y * tanHalf.y, 1.0);
    vec3 p;
    if (dist <= 0.0) {
        p = normalize(d);
    } else {
        float a = dot(d, d), b = -2.0 * dist * d.z, c = dist * dist - 1.0;
        float s = (-b + sqrt(max(0.0, b * b - 4.0 * a * c))) / (2.0 * a);
        p = vec3(s * d.x, s * d.y, -dist + s * d.z);
    }
    vec3 w = R * p;
    float lon = atan(w.x, w.z);
    float lat = atan(w.y, length(w.xz));
    float u = (0.5 + lon / (2.0 * PI)) * float(srcSize.x) - 0.5;
    float v = (0.5 - lat / PI) * float(srcSize.y) - 0.5;
    float fu = floor(u), fv = floor(v);
    vec4 wx = cr(u - fu), wy = cr(v - fv);
    int x0 = int(fu) - 1, y0 = int(fv) - 1;
    float acc = 0.0;
    for (int j = 0; j < 4; j++) {
        float row = 0.0;
        for (int i = 0; i < 4; i++) row += wx[i] * px(x0 + i, y0 + j);
        acc += wy[j] * row;
    }
    return clamp(acc, 0.0, 1.0);
}

void main() {
    float acc = 0.0;
    if (ss <= 1) {
        acc = sampleAt(gl_FragCoord.xy);
    } else {
        for (int j = 0; j < ss; j++)
            for (int i = 0; i < ss; i++)
                acc += sampleAt(gl_FragCoord.xy - 0.5 + (vec2(i, j) + 0.5) / float(ss));
        acc /= float(ss * ss);
    }
    frag = acc * weight;
}
"""


def make_context():
    errors = []
    for kw in ({}, {"backend": "egl"}):
        try:
            return moderngl.create_standalone_context(require=330, **kw)
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
    raise RuntimeError("could not create an OpenGL 3.3 context: " + " | ".join(errors))


class GLReframer:
    """src_fmt: (chroma_w_div, chroma_h_div, bytes_per_sample). out_chroma: '422' or '420'."""

    def __init__(self, src_w, src_h, src_fmt, out_w, out_h, out_chroma="422"):
        self.ctx = make_context()
        cw, ch, bps = src_fmt
        dtype = "f1" if bps == 1 else "nu2"
        self.src_sizes = [(src_w, src_h), (src_w // cw, src_h // ch), (src_w // cw, src_h // ch)]
        self.src_bytes = [w * h * bps for w, h in self.src_sizes]
        self.src_tex = [self.ctx.texture(s, 1, dtype=dtype) for s in self.src_sizes]
        for t in self.src_tex:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        ocw, och = (2, 1) if out_chroma == "422" else (2, 2)
        self.out_sizes = [(out_w, out_h), (out_w // ocw, out_h // och), (out_w // ocw, out_h // och)]
        self.out_tex = [self.ctx.texture(s, 1, dtype="nu2") for s in self.out_sizes]
        self.fbos = [self.ctx.framebuffer(color_attachments=[t]) for t in self.out_tex]
        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.vao = self.ctx.vertex_array(self.prog, [])
        self.prog["src"].value = 0
        self.out_w, self.out_h = out_w, out_h
        self.frame_in = sum(self.src_bytes)
        self.frame_out = sum(w * h * 2 for w, h in self.out_sizes)
        info = self.ctx.info
        print(f"[gpu] {info.get('GL_RENDERER')} | max texture {info.get('GL_MAX_TEXTURE_SIZE')}", file=sys.stderr)
        if max(src_w, src_h) > int(info.get("GL_MAX_TEXTURE_SIZE", 16384)):
            raise RuntimeError("source is larger than this GPU's max texture size")

    def upload(self, frame):
        mv = memoryview(frame)
        off = 0
        for tex, n in zip(self.src_tex, self.src_bytes):
            tex.write(mv[off:off + n])
            off += n

    def clear(self):
        for fbo in self.fbos:
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0)

    def draw(self, cam, weight=1.0):
        """Add this camera's view of the uploaded frame, scaled by weight, into the output planes."""
        r = np.array(camera.rotation(cam["yaw"], cam["pitch"], cam["roll"]), dtype="f4")
        self.prog["R"].write(r.T.tobytes())  # GLSL mat3 is column-major
        hfov = cam["fov"]
        vfov = camera.vfov_from_hfov(hfov, self.out_w, self.out_h)
        dist = float(cam.get("distance", 0.0))
        self.prog["tanHalf"].value = (np.tan(np.radians(hfov) / 2), np.tan(np.radians(vfov) / 2))
        self.prog["dist"].value = dist
        self.prog["weight"].value = float(weight)
        self.prog["ss"].value = 2 if (dist > 0.15 or hfov > 115) else 1
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        for i, (fbo, size) in enumerate(zip(self.fbos, self.out_sizes)):
            self.src_tex[i].use(location=0)
            self.prog["srcSize"].value = self.src_sizes[i]
            self.prog["outSize"].value = (float(size[0]), float(size[1]))
            fbo.use()
            fbo.viewport = (0, 0, size[0], size[1])
            self.vao.render(moderngl.TRIANGLES, vertices=3)

    def read(self):
        out = bytearray()
        for tex in self.out_tex:
            out += tex.read()  # native R16 read; fbo.read(dtype='u2') asks for an integer format
        return bytes(out)

    def render(self, frame, cam):
        """One frame, one camera. Returns planar 16-bit LE YUV."""
        self.upload(frame)
        self.clear()
        self.draw(cam, 1.0)
        return self.read()

    def release(self):
        self.ctx.release()
