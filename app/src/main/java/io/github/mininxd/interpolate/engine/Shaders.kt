package io.github.mininxd.interpolate.engine

/**
 * GLSL ES 1.00 shaders. Everything runs on GLES 2.0 so it works on practically every device.
 *
 * Motion (default):
 *   per source frame:  OES -> RGBA (copy) -> luma/8 (downsample)
 *   per source pair:   block-matching motion search on luma/8 -> 3x3 vector smoothing
 *   per output frame:  warp prev/next along the vector field to time t, blend, and fall back to a
 *                      plain cross-fade where the warp disagrees (occlusions).
 * Motion HQ adds a luma/4 refinement around the coarse vectors, computes vectors in both
 * directions and lets every output pixel pick the direction whose warp agrees best.
 * Optical flow runs pyramidal Lucas-Kanade (1/32 .. 1/4) with sub-pixel vectors packed into
 * RGBA8 (16 bits per component).
 * AI modes upload the network output and add back full-resolution detail from the motion warp.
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

    /** Luma at 1/4 resolution: four bilinear taps one source texel from the centre ≈ a 4x4 box. */
    const val LUMA_DOWN4 = """$PRECISION
varying vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uSrcTexel;
float luma(vec2 uv) { return dot(texture2D(uTex, uv).rgb, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    vec2 o = uSrcTexel;
    float l = 0.25 * (luma(vUv + vec2(-o.x, -o.y)) + luma(vUv + vec2(o.x, -o.y))
                    + luma(vUv + vec2(-o.x, o.y)) + luma(vUv + vec2(o.x, o.y)));
    gl_FragColor = vec4(l, l, l, 1.0);
}
"""

    /** Four-tap box filter (spread in source texels), used for pyramid reduction and AI input downscaling. */
    const val COPY_2D = """$PRECISION
varying vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uSrcTexel;
uniform float uSpread;
void main() {
    vec2 o = uSrcTexel * uSpread;
    vec3 c = texture2D(uTex, vUv + vec2(-o.x, -o.y)).rgb + texture2D(uTex, vUv + vec2(o.x, -o.y)).rgb
           + texture2D(uTex, vUv + vec2(-o.x, o.y)).rgb + texture2D(uTex, vUv + vec2(o.x, o.y)).rgb;
    gl_FragColor = vec4(c * 0.25, 1.0);
}
"""

    /** Search range of the Motion HQ refinement, in luma/4 texels (coarse ±10 plus local ±2). */
    const val HQ_RANGE = 12

    /**
     * Motion HQ refinement on luma/4. Candidates are the coarse vector at this pixel and its four
     * neighbours (scaled to 1/4 units) plus zero; the best one is refined by a ±2 full search.
     * Coarse input encoding: rg = d8 / (2R) + 0.5. Output: rg = d4 / (2 HQ_RANGE) + 0.5, b = error.
     */
    const val MOTION_REFINE = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uCoarse;
uniform vec2 uTexel;
uniform vec2 uCoarseTexel;
const float R = ${SEARCH_RADIUS}.0;
const float HR = ${HQ_RANGE}.0;
float c0; float c1; float c2; float c3; float c4;
float sad(vec2 d) {
    vec2 tx = uTexel;
    vec2 p = vUv + d * tx;
    return abs(texture2D(uPrev, p).r - c0)
         + abs(texture2D(uPrev, p + vec2(tx.x, 0.0)).r - c1)
         + abs(texture2D(uPrev, p - vec2(tx.x, 0.0)).r - c2)
         + abs(texture2D(uPrev, p + vec2(0.0, tx.y)).r - c3)
         + abs(texture2D(uPrev, p - vec2(0.0, tx.y)).r - c4)
         + 0.002 * dot(d, d) / 4.0;
}
vec2 coarseAt(vec2 uv) { return floor(((texture2D(uCoarse, uv).rg - 0.5) * 2.0 * R) * 2.0 + 0.5); }
void main() {
    vec2 tx = uTexel;
    c0 = texture2D(uNext, vUv).r;
    c1 = texture2D(uNext, vUv + vec2(tx.x, 0.0)).r;
    c2 = texture2D(uNext, vUv - vec2(tx.x, 0.0)).r;
    c3 = texture2D(uNext, vUv + vec2(0.0, tx.y)).r;
    c4 = texture2D(uNext, vUv - vec2(0.0, tx.y)).r;
    vec2 best = vec2(0.0);
    float bestS = sad(best);
    vec2 ct = uCoarseTexel;
    vec2 cand[5];
    cand[0] = coarseAt(vUv);
    cand[1] = coarseAt(vUv + vec2(ct.x, 0.0));
    cand[2] = coarseAt(vUv - vec2(ct.x, 0.0));
    cand[3] = coarseAt(vUv + vec2(0.0, ct.y));
    cand[4] = coarseAt(vUv - vec2(0.0, ct.y));
    for (int k = 0; k < 5; k++) {
        float s = sad(cand[k]);
        if (s < bestS) { bestS = s; best = cand[k]; }
    }
    vec2 center = best;
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            vec2 d = clamp(center + vec2(float(i), float(j)), vec2(-HR), vec2(HR));
            float s = sad(d);
            if (s < bestS) { bestS = s; best = d; }
        }
    }
    gl_FragColor = vec4(best / (2.0 * HR) + 0.5, clamp(bestS, 0.0, 1.0), 1.0);
}
"""

    /**
     * Motion HQ composite. uFwd holds d (next(x) ≈ prev(x + d)), uBwd holds e
     * (prev(x) ≈ next(x + e)). Each pixel warps with both and weights them by how well the two
     * warped frames agree, then falls back to a cross-fade where neither agrees.
     */
    const val COMPOSITE_HQ = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uFwd;
uniform sampler2D uBwd;
uniform vec2 uRange;
uniform float uT;
void main() {
    vec3 blend = mix(texture2D(uPrev, vUv).rgb, texture2D(uNext, vUv).rgb, uT);
    vec2 d = (texture2D(uFwd, vUv).rg * 2.0 - 1.0) * uRange;
    vec2 e = (texture2D(uBwd, vUv).rg * 2.0 - 1.0) * uRange;
    vec3 a1 = texture2D(uPrev, vUv + uT * d).rgb;
    vec3 b1 = texture2D(uNext, vUv - (1.0 - uT) * d).rgb;
    vec3 a2 = texture2D(uPrev, vUv - uT * e).rgb;
    vec3 b2 = texture2D(uNext, vUv + (1.0 - uT) * e).rgb;
    float e1 = length(a1 - b1);
    float e2 = length(a2 - b2);
    float w1 = 1.0 / (0.01 + e1 * e1);
    float w2 = 1.0 / (0.01 + e2 * e2);
    vec3 warped = (mix(a1, b1, uT) * w1 + mix(a2, b2, uT) * w2) / (w1 + w2);
    float err = min(e1, e2);
    // In occlusions only one side is visible: prefer the nearer source frame over a ghosted mix.
    vec3 side = uT < 0.5 ? (e1 < e2 ? a1 : a2) : (e1 < e2 ? b1 : b2);
    vec3 fallback = mix(side, blend, 0.5);
    gl_FragColor = vec4(mix(warped, fallback, smoothstep(0.10, 0.32, err)), 1.0);
}
"""

    /** Flow vectors are stored in full-resolution pixels, mapped from ±FLOW_RANGE to 0..1, 16 bits each. */
    const val FLOW_RANGE = 128

    private const val FLOW_PACK = """
const float FLOW_RANGE = ${FLOW_RANGE}.0;
vec2 pack1(float v) {
    v = clamp(v, 0.0, 1.0) * 255.0;
    float hi = floor(v);
    return vec2(hi / 255.0, fract(v));
}
float unpack1(vec2 p) { return (floor(p.x * 255.0 + 0.5) + p.y) / 255.0; }
vec4 packFlow(vec2 f) { vec2 v = f / (2.0 * FLOW_RANGE) + 0.5; return vec4(pack1(v.x), pack1(v.y)); }
vec2 unpackRaw(vec4 c) { return (vec2(unpack1(c.rg), unpack1(c.ba)) - 0.5) * 2.0 * FLOW_RANGE; }
// Manual bilinear filter: packed texels must be sampled with GL_NEAREST.
vec2 sampleFlow(sampler2D tex, vec2 uv, vec2 size) {
    vec2 p = uv * size - 0.5;
    vec2 f = fract(p);
    vec2 base = (floor(p) + 0.5) / size;
    vec2 t = 1.0 / size;
    vec2 a = unpackRaw(texture2D(tex, base));
    vec2 b = unpackRaw(texture2D(tex, base + vec2(t.x, 0.0)));
    vec2 c = unpackRaw(texture2D(tex, base + vec2(0.0, t.y)));
    vec2 d = unpackRaw(texture2D(tex, base + t));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
"""

    /**
     * One Lucas-Kanade iteration at one pyramid level, 5x5 window. Finds d with
     * next(x) ≈ prev(x + d), starting from the estimate in uFlow (any resolution).
     * uFull is the full-resolution frame size used for the pixel units of the flow.
     */
    const val FLOW_LK = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uFlow;
uniform vec2 uFlowSize;
uniform vec2 uTexel;
uniform vec2 uFull;
uniform float uHasFlow;
$FLOW_PACK
void main() {
    vec2 f = uHasFlow > 0.5 ? sampleFlow(uFlow, vUv, uFlowSize) : vec2(0.0);
    vec2 duv = f / uFull;
    vec2 tx = uTexel;
    float gxx = 0.0; float gxy = 0.0; float gyy = 0.0; float bx = 0.0; float by = 0.0;
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            vec2 o = vec2(float(i), float(j)) * tx;
            float w = (abs(float(i)) + abs(float(j)) <= 2.0) ? 1.0 : 0.5;
            vec2 q = vUv + o + duv;
            float i1 = texture2D(uNext, vUv + o).r;
            float i0 = texture2D(uPrev, q).r;
            float gx = 0.5 * (texture2D(uPrev, q + vec2(tx.x, 0.0)).r - texture2D(uPrev, q - vec2(tx.x, 0.0)).r);
            float gy = 0.5 * (texture2D(uPrev, q + vec2(0.0, tx.y)).r - texture2D(uPrev, q - vec2(0.0, tx.y)).r);
            float it = i0 - i1;
            gxx += w * gx * gx; gxy += w * gx * gy; gyy += w * gy * gy;
            bx += w * gx * it; by += w * gy * it;
        }
    }
    float lambda = 2e-4;
    gxx += lambda; gyy += lambda;
    float det = gxx * gyy - gxy * gxy;
    vec2 step = det > 1e-10 ? -vec2(gyy * bx - gxy * by, gxx * by - gxy * bx) / det : vec2(0.0);
    float len = length(step);
    if (len > 1.5) step *= 1.5 / len;
    vec2 flow = f + step * tx * uFull;
    gl_FragColor = packFlow(flow);
}
"""

    /** Optical flow composite, same warp and occlusion rule as [COMPOSITE] but with packed sub-pixel flow. */
    const val COMPOSITE_FLOW = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uFlow;
uniform vec2 uFlowSize;
uniform vec2 uFull;
uniform float uT;
$FLOW_PACK
void main() {
    vec3 blend = mix(texture2D(uPrev, vUv).rgb, texture2D(uNext, vUv).rgb, uT);
    vec2 d = sampleFlow(uFlow, vUv, uFlowSize) / uFull;
    vec3 a = texture2D(uPrev, vUv + uT * d).rgb;
    vec3 b = texture2D(uNext, vUv - (1.0 - uT) * d).rgb;
    float err = length(a - b);
    vec3 side = uT < 0.5 ? a : b;
    vec3 fallback = mix(side, blend, 0.5);
    gl_FragColor = vec4(mix(mix(a, b, uT), fallback, smoothstep(0.12, 0.35, err)), 1.0);
}
"""

    /**
     * AI composite. The network ran at a low fixed resolution; uA/uB are its frames (mixed by uW).
     * Full-resolution detail is taken from the block-matching warp: detail = warp - lowpass(warp),
     * where the low-pass approximates the AI resolution with four taps half an AI texel apart.
     */
    const val COMPOSITE_AI = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uMv;
uniform sampler2D uA;
uniform sampler2D uB;
uniform vec2 uRange;
uniform vec2 uAiTexel;
uniform float uT;
uniform float uW;
vec3 warpAt(vec2 uv) {
    vec2 d = (texture2D(uMv, uv).rg * 2.0 - 1.0) * uRange;
    return mix(texture2D(uPrev, uv + uT * d).rgb, texture2D(uNext, uv - (1.0 - uT) * d).rgb, uT);
}
void main() {
    vec2 d = (texture2D(uMv, vUv).rg * 2.0 - 1.0) * uRange;
    vec3 a = texture2D(uPrev, vUv + uT * d).rgb;
    vec3 b = texture2D(uNext, vUv - (1.0 - uT) * d).rgb;
    vec3 base = mix(a, b, uT);
    vec2 h = 0.5 * uAiTexel;
    vec3 low = 0.25 * (warpAt(vUv + vec2(-h.x, -h.y)) + warpAt(vUv + vec2(h.x, -h.y))
                     + warpAt(vUv + vec2(-h.x, h.y)) + warpAt(vUv + vec2(h.x, h.y)));
    float trust = 1.0 - smoothstep(0.10, 0.30, length(a - b));
    vec3 ai = mix(texture2D(uA, vUv).rgb, texture2D(uB, vUv).rgb, uW);
    gl_FragColor = vec4(clamp(ai + (base - low) * trust, 0.0, 1.0), 1.0);
}
"""
}
