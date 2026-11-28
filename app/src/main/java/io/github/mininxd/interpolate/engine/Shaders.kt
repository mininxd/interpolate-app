package io.github.mininxd.interpolate.engine

/**
 * GLSL ES 1.00 shaders. Everything runs on GLES 2.0 so it works on practically every device.
 *
 * Pipeline per source frame:  OES -> RGBA (copy)  -> luma/8 (downsample)
 * Per source frame pair:      block-matching motion search on luma/8 -> 3x3 vector smoothing
 * Per output frame:           warp prev/next along the vector field to time t, blend, and fall
 *                             back to a plain cross-fade where the warp disagrees (occlusions).
 */
internal object Shaders {
    /** Max search radius in low-res texels (x8 in full resolution => ±40 px per source frame). */
    const val SEARCH_RADIUS = 5

    /** Full-resolution frames are downscaled by this factor for motion estimation. */
    const val MOTION_SCALE = 8

    const val VERTEX = """
attribute vec4 aPosition;
attribute vec4 aTexCoord;
uniform mat4 uTexMatrix;
varying vec2 vUv;
void main() {
    gl_Position = aPosition;
    vUv = (uTexMatrix * aTexCoord).xy;
}
"""

    private const val PRECISION = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
"""

    const val COPY_OES = """#extension GL_OES_EGL_image_external : require
$PRECISION
varying vec2 vUv;
uniform samplerExternalOES uTex;
void main() {
    gl_FragColor = vec4(texture2D(uTex, vUv).rgb, 1.0);
}
"""

    /** 4 bilinear taps ≈ a 4x4 box filter, converted to Rec.709 luma. */
    const val LUMA_DOWN = """$PRECISION
varying vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uSrcTexel;
float luma(vec2 uv) { return dot(texture2D(uTex, uv).rgb, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    vec2 o = uSrcTexel * 2.0;
    float l = 0.25 * (luma(vUv + vec2(-o.x, -o.y)) + luma(vUv + vec2(o.x, -o.y))
                    + luma(vUv + vec2(-o.x, o.y)) + luma(vUv + vec2(o.x, o.y)));
    gl_FragColor = vec4(l, l, l, 1.0);
}
"""

    /**
     * Exhaustive block matching on the low-res luma. For every block of the *next* frame we find the
     * displacement d where it best matches the *previous* frame (next(x) ≈ prev(x + d)), using a
     * 5-tap cross SAD and a small penalty that favours short vectors in flat areas.
     * Output: rg = d / (2R) + 0.5, b = match error.
     */
    const val MOTION_SEARCH = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform vec2 uTexel;
const int R = $SEARCH_RADIUS;
void main() {
    vec2 tx = uTexel;
    float c0 = texture2D(uNext, vUv).r;
    float c1 = texture2D(uNext, vUv + vec2(tx.x, 0.0)).r;
    float c2 = texture2D(uNext, vUv - vec2(tx.x, 0.0)).r;
    float c3 = texture2D(uNext, vUv + vec2(0.0, tx.y)).r;
    float c4 = texture2D(uNext, vUv - vec2(0.0, tx.y)).r;
    float best = 1000.0;
    vec2 bestD = vec2(0.0);
    for (int j = -R; j <= R; j++) {
        for (int i = -R; i <= R; i++) {
            vec2 d = vec2(float(i), float(j));
            vec2 p = vUv + d * tx;
            float s = abs(texture2D(uPrev, p).r - c0)
                    + abs(texture2D(uPrev, p + vec2(tx.x, 0.0)).r - c1)
                    + abs(texture2D(uPrev, p - vec2(tx.x, 0.0)).r - c2)
                    + abs(texture2D(uPrev, p + vec2(0.0, tx.y)).r - c3)
                    + abs(texture2D(uPrev, p - vec2(0.0, tx.y)).r - c4);
            s += 0.004 * dot(d, d);
            if (s < best) { best = s; bestD = d; }
        }
    }
    gl_FragColor = vec4(bestD / float(2 * R) + 0.5, clamp(best, 0.0, 1.0), 1.0);
}
"""

    /** 3x3 weighted smoothing of the vector field (weights favour reliable, low-error vectors). */
    const val MOTION_SMOOTH = """$PRECISION
varying vec2 vUv;
uniform sampler2D uMv;
uniform vec2 uTexel;
void main() {
    vec3 acc = vec3(0.0);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec4 m = texture2D(uMv, vUv + vec2(float(i), float(j)) * uTexel);
            float w = (i == 0 && j == 0 ? 2.0 : 1.0) / (0.02 + m.b);
            acc += vec3(m.rg * w, w);
        }
    }
    vec4 c = texture2D(uMv, vUv);
    gl_FragColor = vec4(acc.xy / acc.z, c.b, 1.0);
}
"""

    /**
     * Synthesizes the frame at phase t in (0..1) between prev and next.
     * uRange converts the encoded vector to UV units: R * lowResTexel.
     */
    const val COMPOSITE = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uMv;
uniform vec2 uRange;
uniform float uT;
uniform float uMotion;
void main() {
    vec4 blend = mix(texture2D(uPrev, vUv), texture2D(uNext, vUv), uT);
    vec2 d = (texture2D(uMv, vUv).rg * 2.0 - 1.0) * uRange;
    vec4 a = texture2D(uPrev, vUv + uT * d);
    vec4 b = texture2D(uNext, vUv - (1.0 - uT) * d);
    vec4 warped = mix(a, b, uT);
    float err = length(a.rgb - b.rgb);
    float fallback = smoothstep(0.12, 0.35, err);
    vec4 mc = mix(warped, blend, fallback);
    gl_FragColor = vec4(mix(blend, mc, uMotion).rgb, 1.0);
}
"""
}
