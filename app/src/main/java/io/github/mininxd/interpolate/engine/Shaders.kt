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

    /** Plain 2D texture copy (used to feed the stabilization warp result into the frame ring). */
    const val COPY_PLAIN = """$PRECISION
varying vec2 vUv;
uniform sampler2D uTex;
void main() {
    gl_FragColor = vec4(texture2D(uTex, vUv).rgb, 1.0);
}
"""


    /**
     * Like [VERTEX], but the transformed coordinate is passed as a homogeneous vec4 so the
     * fragment shader can divide by w. Required for a 3x3 homography; a similarity/affine
     * matrix has w = 1 and is unchanged.
     */
    const val VERTEX_HOMOG = """
attribute vec4 aPosition;
attribute vec4 aTexCoord;
uniform mat4 uTexMatrix;
varying vec4 vH;
void main() {
    gl_Position = aPosition;
    vH = uTexMatrix * aTexCoord;
}
"""

    const val COPY_OES_HOMOG = """#extension GL_OES_EGL_image_external : require
$PRECISION
varying vec4 vH;
uniform samplerExternalOES uTex;
void main() {
    vec2 uv = vH.xy / max(abs(vH.w), 1.0e-6);
    gl_FragColor = vec4(texture2D(uTex, uv).rgb, 1.0);
}
"""

    /**
     * Mesh warp of an OES texture. [uMesh] is a small RG texture holding source UVs packed as
     * `uv * 0.5 + 0.25` (so values slightly outside 0..1 survive an 8-bit upload). Output UV
     * selects a grid location; bilinear filtering interpolates the source UV, then [uTexMatrix]
     * (the decoder transform) is applied with a perspective divide.
     */
    /** Passes the quad UV through unchanged (the fragment shader applies the warp). */
    const val VERTEX_PASS = """
attribute vec4 aPosition;
attribute vec4 aTexCoord;
varying vec2 vUv;
void main() {
    gl_Position = aPosition;
    vUv = aTexCoord.xy;
}
"""

    const val COPY_OES_MESH = """#extension GL_OES_EGL_image_external : require
$PRECISION
varying vec2 vUv;
uniform samplerExternalOES uTex;
uniform sampler2D uMesh;
uniform mat4 uTexMatrix;
void main() {
    vec2 stored = texture2D(uMesh, vUv).rg * 2.0 - 0.5;
    vec4 oes = uTexMatrix * vec4(stored, 0.0, 1.0);
    vec2 uv = oes.xy / max(abs(oes.w), 1.0e-6);
    gl_FragColor = vec4(texture2D(uTex, uv).rgb, 1.0);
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

    /**
     * Motion-Adaptive Interpolation (simplified): per pixel, the local luma difference between
     * the two source frames and the magnitude of the block-matching vector decide the recipe.
     * Static areas take the plain cross-fade (exact where nothing moves), moving areas whose
     * warp agrees take the motion-compensated blend, and moving areas whose warp disagrees
     * (occlusions, scene cuts) take the warped sample of the nearer source frame instead of a
     * ghosted mix.
     */
    const val COMPOSITE_ADAPTIVE = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uMv;
uniform vec2 uRange;
uniform vec2 uTexel;
uniform float uT;
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    vec3 pc = texture2D(uPrev, vUv).rgb;
    vec3 nc = texture2D(uNext, vUv).rgb;
    // Local frame difference: centre plus the 4-neighbourhood, on luma.
    float diff = abs(luma(pc) - luma(nc));
    diff += abs(luma(texture2D(uPrev, vUv + vec2(uTexel.x, 0.0)).rgb) - luma(texture2D(uNext, vUv + vec2(uTexel.x, 0.0)).rgb));
    diff += abs(luma(texture2D(uPrev, vUv - vec2(uTexel.x, 0.0)).rgb) - luma(texture2D(uNext, vUv - vec2(uTexel.x, 0.0)).rgb));
    diff += abs(luma(texture2D(uPrev, vUv + vec2(0.0, uTexel.y)).rgb) - luma(texture2D(uNext, vUv + vec2(0.0, uTexel.y)).rgb));
    diff += abs(luma(texture2D(uPrev, vUv - vec2(0.0, uTexel.y)).rgb) - luma(texture2D(uNext, vUv - vec2(0.0, uTexel.y)).rgb));
    diff *= 0.2;
    vec2 d = (texture2D(uMv, vUv).rg * 2.0 - 1.0) * uRange;
    vec3 a = texture2D(uPrev, vUv + uT * d).rgb;
    vec3 b = texture2D(uNext, vUv - (1.0 - uT) * d).rgb;
    vec3 cross = mix(pc, nc, uT);
    vec3 mc = mix(a, b, uT);
    vec3 nearer = uT < 0.5 ? a : b;
    float agree = 1.0 - smoothstep(0.12, 0.35, length(a - b));
    float rangeLen = max(uRange.x, uRange.y);
    float motion = smoothstep(0.0, 0.6, rangeLen > 0.0 ? length(d) / rangeLen : 0.0);
    float activity = clamp(max(motion, smoothstep(0.03, 0.18, diff)), 0.0, 1.0);
    vec3 moving = mix(mc, nearer, (1.0 - agree) * motion);
    gl_FragColor = vec4(mix(cross, moving, activity), 1.0);
}
"""

    /**
     * Block Matching composite with overlapped block motion compensation (OBMC, simplified):
     * instead of warping with the single smoothed vector at this pixel, the four neighbouring
     * block-centre vectors each warp the pixel and the results are blended with raised-cosine
     * window weights based on the pixel's position inside its block, which hides the block
     * boundaries of the plain per-pixel warp. Falls back toward a cross-fade where the four
     * warps disagree strongly.
     */
    const val COMPOSITE_OBMC = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uMv;
uniform vec2 uRange;
uniform vec2 uLowSize;
uniform float uT;
const float PI = 3.14159265;
vec2 vecAt(vec2 cell) {
    return (texture2D(uMv, (cell + 0.5) / uLowSize).rg * 2.0 - 1.0) * uRange;
}
void main() {
    vec3 cross = mix(texture2D(uPrev, vUv).rgb, texture2D(uNext, vUv).rgb, uT);
    vec2 p = vUv * uLowSize - 0.5;
    vec2 base = floor(p);
    vec2 f = p - base;
    float wx0 = 0.5 + 0.5 * cos(PI * f.x);
    float wy0 = 0.5 + 0.5 * cos(PI * f.y);
    // Neighbour weights: (wx for the left centre, 1-wx for the right one) x (same in y).
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    float errAcc = 0.0;
    for (int j = 0; j <= 1; j++) {
        for (int i = 0; i <= 1; i++) {
            vec2 cell = base + vec2(float(i), float(j));
            float w = (i == 0 ? wx0 : 1.0 - wx0) * (j == 0 ? wy0 : 1.0 - wy0);
            vec2 d = vecAt(cell);
            vec3 a = texture2D(uPrev, vUv + uT * d).rgb;
            vec3 b = texture2D(uNext, vUv - (1.0 - uT) * d).rgb;
            acc += mix(a, b, uT) * w;
            errAcc += length(a - b) * w;
            wsum += w;
        }
    }
    vec3 obmc = wsum > 1e-5 ? acc / wsum : cross;
    float err = wsum > 1e-5 ? errAcc / wsum : 0.0;
    gl_FragColor = vec4(mix(obmc, cross, smoothstep(0.15, 0.40, err)), 1.0);
}
"""

    /**
     * Motion-Compensated Median (simplified): three candidates for every output pixel — the
     * forward warp of prev, the backward warp of next, and the plain cross-fade — combined by a
     * per-channel median (the cross-fade clamped between the two warps). Where one warp is an
     * outlier (occlusion on one side) the median discards it instead of averaging it in.
     */
    const val COMPOSITE_MEDIAN = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uMv;
uniform vec2 uRange;
uniform float uT;
void main() {
    vec3 pc = texture2D(uPrev, vUv).rgb;
    vec3 nc = texture2D(uNext, vUv).rgb;
    vec2 d = (texture2D(uMv, vUv).rg * 2.0 - 1.0) * uRange;
    vec3 a = texture2D(uPrev, vUv + uT * d).rgb;
    vec3 b = texture2D(uNext, vUv - (1.0 - uT) * d).rgb;
    vec3 cross = mix(pc, nc, uT);
    // Per-channel median of (a, b, cross): cross clamped into the [min(a,b), max(a,b)] range.
    vec3 med = clamp(cross, min(a, b), max(a, b));
    gl_FragColor = vec4(med, 1.0);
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

    /**
     * Draws the centre of an upscaled tile. The tile texture is stored top-down, so v is flipped;
     * [uMin]..[uMax] is the part of the tile that belongs to this output rectangle.
     */
    const val UPSCALE_TILE = """$PRECISION
varying vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uMin;
uniform vec2 uMax;
void main() {
    vec2 uv = mix(uMin, uMax, vec2(vUv.x, 1.0 - vUv.y));
    gl_FragColor = vec4(texture2D(uTex, uv).rgb, 1.0);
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

    /** Luma box filter with a configurable tap spread (in source texels). */
    const val LUMA_BOX = """$PRECISION
varying vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uSrcTexel;
uniform float uSpread;
float luma(vec2 uv) { return dot(texture2D(uTex, uv).rgb, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    vec2 o = uSrcTexel * uSpread;
    float l = 0.25 * (luma(vUv + vec2(-o.x, -o.y)) + luma(vUv + vec2(o.x, -o.y))
                    + luma(vUv + vec2(-o.x, o.y)) + luma(vUv + vec2(o.x, o.y)));
    gl_FragColor = vec4(l, l, l, 1.0);
}
"""

    /** Band values are stored as 0.5 + v * BAND_SCALE in 8 bits. */
    private const val BAND_CODEC = """
const float BAND_SCALE = 2.0;
vec3 encBand(vec3 v) { return clamp(v * BAND_SCALE + 0.5, 0.0, 1.0); }
vec3 decBand(vec3 c) { return (c - 0.5) / BAND_SCALE; }
"""

    /**
     * Riesz pyramid level (Wadhwa et al. 2014): band B = G(L) - upsample(G(L+1)) and its Riesz
     * transform approximated by central differences, R1 = (B(x-1) - B(x+1)) / 2, R2 likewise in y.
     * Output: (B, R1, R2) encoded.
     */
    const val RIESZ = """$PRECISION
varying vec2 vUv;
uniform sampler2D uFine;
uniform sampler2D uCoarse;
uniform vec2 uTexel;
$BAND_CODEC
float band(vec2 uv) { return texture2D(uFine, uv).r - texture2D(uCoarse, uv).r; }
void main() {
    vec2 tx = uTexel;
    float b = band(vUv);
    float r1 = 0.5 * (band(vUv - vec2(tx.x, 0.0)) - band(vUv + vec2(tx.x, 0.0)));
    float r2 = 0.5 * (band(vUv - vec2(0.0, tx.y)) - band(vUv + vec2(0.0, tx.y)));
    gl_FragColor = vec4(encBand(vec3(b, r1, r2)), 1.0);
}
"""

    /**
     * Phase interpolation of one Riesz band, added onto the reconstruction of the coarser levels.
     * Local phase vector v = phi * orientation (phi = atan(|R|, B)). The phase difference along the
     * reference orientation is wrapped to (-pi, pi] and scaled by t; amplitude is cross-faded.
     * The frame with the larger amplitude is the reference. Where the difference is ambiguous
     * (close to pi) the band is cross-faded instead.
     */
    const val PHASE_BAND = """$PRECISION
varying vec2 vUv;
uniform sampler2D uRp;
uniform sampler2D uRn;
uniform sampler2D uBase;
uniform sampler2D uBaseN;
uniform float uBaseIsGauss;
uniform float uT;
$BAND_CODEC
const float PI = 3.14159265;
float wrapPi(float a) { return a - 2.0 * PI * floor((a + PI) / (2.0 * PI)); }
void main() {
    vec3 p = decBand(texture2D(uRp, vUv).rgb);
    vec3 n = decBand(texture2D(uRn, vUv).rgb);
    float rp = length(p.yz);
    float rn = length(n.yz);
    float ap = length(p);
    float an = length(n);
    float php = atan(rp, p.x);
    float phn = atan(rn, n.x);
    vec2 dp = rp > 1e-5 ? p.yz / rp : vec2(1.0, 0.0);
    vec2 dn = rn > 1e-5 ? n.yz / rn : vec2(1.0, 0.0);
    vec2 vp = php * dp;
    vec2 vn = phn * dn;
    float amp = mix(ap, an, uT);
    float bt;
    float d;
    if (ap >= an) {
        d = wrapPi(dot(vn - vp, dp));
        bt = amp * cos(php + uT * d);
    } else {
        d = wrapPi(dot(vp - vn, dn));
        bt = amp * cos(phn + (1.0 - uT) * d);
    }
    float linear = mix(p.x, n.x, uT);
    bt = mix(bt, linear, smoothstep(0.75 * PI, 0.95 * PI, abs(d)));
    float base = uBaseIsGauss > 0.5
        ? mix(texture2D(uBase, vUv).r, texture2D(uBaseN, vUv).r, uT)
        : texture2D(uBase, vUv).r;
    float v = base + bt;
    gl_FragColor = vec4(v, v, v, 1.0);
}
"""

    /** Phase result is luma at 1/2 size: colour and the finest detail are cross-faded, luma is corrected. */
    const val PHASE_COMPOSITE = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uRec;
uniform sampler2D uGp;
uniform sampler2D uGn;
uniform float uT;
void main() {
    vec3 blend = mix(texture2D(uPrev, vUv).rgb, texture2D(uNext, vUv).rgb, uT);
    float lumaBlend = mix(texture2D(uGp, vUv).r, texture2D(uGn, vUv).r, uT);
    float lumaPhase = texture2D(uRec, vUv).r;
    gl_FragColor = vec4(clamp(blend + (lumaPhase - lumaBlend), 0.0, 1.0), 1.0);
}
"""

    /**
     * Splatting importance metric per flow texel of the source frame: brightness-constancy error
     * |I_src(p) - I_dst(p + F(p))| on luma/4. Low error = visible, high error = likely occluded.
     */
    const val IMPORTANCE = """$PRECISION
varying vec2 vUv;
uniform sampler2D uSrc;
uniform sampler2D uDst;
uniform sampler2D uFlow;
uniform vec2 uFull;
$FLOW_PACK
void main() {
    vec2 f = unpackRaw(texture2D(uFlow, vUv)) / uFull;
    float e = abs(texture2D(uSrc, vUv).r - texture2D(uDst, vUv + f).r);
    gl_FragColor = vec4(e, e, e, 1.0);
}
"""

    /**
     * Forward softmax splatting (Niklaus and Liu 2020, simplified), done as a gather: every output
     * pixel looks at the 5x5 flow texels around its back-projected position, moves each one forward
     * to time t and accumulates it with a bilinear footprint times exp(-alpha * importance error).
     * Colours are fetched with the splatted flow. Both frames are splatted (prev with forward flow
     * to t, next with backward flow to 1-t) and normalised; where nothing lands (holes) the output
     * falls back to a cross-fade.
     */
    const val SPLAT = """$PRECISION
varying vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uNext;
uniform sampler2D uFlowF;
uniform sampler2D uFlowB;
uniform sampler2D uZF;
uniform sampler2D uZB;
uniform vec2 uFlowSize;
uniform vec2 uFull;
uniform float uT;
$FLOW_PACK
const float ALPHA = 24.0;
vec4 splat(sampler2D flowTex, sampler2D zTex, sampler2D color, float tt) {
    vec2 ft = 1.0 / uFlowSize;
    vec2 guess = unpackRaw(texture2D(flowTex, vUv)) / uFull;
    vec2 cell = (floor((vUv - tt * guess) * uFlowSize) + 0.5) * ft;
    vec4 acc = vec4(0.0);
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            vec2 p = cell + vec2(float(i), float(j)) * ft;
            vec2 f = unpackRaw(texture2D(flowTex, p)) / uFull;
            vec2 d = abs(p + tt * f - vUv) * uFlowSize;
            float k = max(0.0, 1.0 - d.x) * max(0.0, 1.0 - d.y);
            if (k > 0.0) {
                float w = k * exp(-ALPHA * texture2D(zTex, p).r);
                acc += vec4(texture2D(color, vUv - tt * f).rgb * w, w);
            }
        }
    }
    return acc;
}
void main() {
    vec3 blend = mix(texture2D(uPrev, vUv).rgb, texture2D(uNext, vUv).rgb, uT);
    vec4 a = splat(uFlowF, uZF, uPrev, uT);
    vec4 b = splat(uFlowB, uZB, uNext, 1.0 - uT);
    float wa = (1.0 - uT) * a.a;
    float wb = uT * b.a;
    float w = wa + wb;
    vec3 c = w > 1e-4 ? ((1.0 - uT) * a.rgb + uT * b.rgb) / w : blend;
    gl_FragColor = vec4(mix(blend, c, smoothstep(0.0, 0.05, w)), 1.0);
}
"""
}
