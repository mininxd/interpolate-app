package io.github.mininxd.interpolate.engine

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * How strongly the camera path is smoothed, as a window in seconds. The same Gaussian
 * smoother (linear extrapolation at the ends, so a steady pan is not bent) is used by
 * every stabilization method.
 */
enum class StabilizeSmooth(val seconds: Float) {
    WEAK(0.5f),
    NORMAL(1f),
    STRONG(2f),
    ;

    companion object {
        val DEFAULT = NORMAL
    }
}

/**
 * One frame-to-frame camera/content-motion increment, and one cumulative trajectory sample:
 * translation in full-resolution pixels, rotation in radians, log scale. All in stored-frame
 * coordinates (x right, y up — the orientation of the textures in the frame ring).
 *
 * [tx]/[ty] are **content** displacement at the frame centre (a rightward content move is
 * positive [tx]), not camera displacement (which has the opposite sign).
 */
data class MotionDelta(val tx: Float, val ty: Float, val theta: Float, val logScale: Float) {
    operator fun plus(o: MotionDelta) = MotionDelta(tx + o.tx, ty + o.ty, theta + o.theta, logScale + o.logScale)
    operator fun minus(o: MotionDelta) = MotionDelta(tx - o.tx, ty - o.ty, theta - o.theta, logScale - o.logScale)
    operator fun times(s: Float) = MotionDelta(tx * s, ty * s, theta * s, logScale * s)

    companion object {
        val ZERO = MotionDelta(0f, 0f, 0f, 0f)
    }
}

/** A per-frame warp applied at ingest, in stored-frame UV space (v = 0 at the bottom). */
sealed class StabWarp {
    /**
     * 4x4 column-major texture matrix. Affine similarities use w = 1; homographies put the
     * third row of the 3x3 in the matrix's fourth row so the shader can divide by w.
     */
    class Matrix(val matrix: FloatArray) : StabWarp()

    /**
     * A regular grid of source UVs. [uv] holds ([cols] + 1) * ([rows] + 1) pairs (u, v),
     * row-major, v up, that the output-grid nodes should sample from.
     */
    class Mesh(val cols: Int, val rows: Int, val uv: FloatArray) : StabWarp()
}

/**
 * Trajectory maths for stabilization: robust similarity / homography / mesh fits of a
 * displacement field, Gaussian smoothing of the cumulative camera path, and per-frame
 * sampling warps that take each frame from the original path onto the smoothed one.
 */
object StabilizationMath {
    /** Fraction of the frame that stays visible after stabilization (the rest is crop margin). */
    const val CROP_KEEP = 0.9f

    /** Mesh grid used by the AI Mesh method (nodes = cols+1 by rows+1). */
    const val MESH_COLS = 8
    const val MESH_ROWS = 8

    /**
     * Fits one frame-to-frame increment from displacement samples. [samples] holds groups of
     * four floats (x, y, dx, dy): the position in full-res stored-frame pixels and the content
     * displacement from the previous frame to this one at that position. Robust in three steps:
     * a median gate rejects gross outliers (moving objects), a least-squares affine fit follows,
     * and one outlier-rejection iteration refits without the worst residuals. The affine is then
     * decomposed into translation (at the frame centre), rotation and log scale.
     */
    fun fitSimilarity(samples: FloatArray, count: Int, width: Int, height: Int): MotionDelta {
        if (count <= 0) return MotionDelta.ZERO
        val medX = medianOf(samples, count, 2)
        val medY = medianOf(samples, count, 3)
        val translationOnly = MotionDelta(medX, medY, 0f, 0f)
        if (count < MIN_FIT_SAMPLES) return clampDelta(translationOnly, width, height)

        val gated = IntArray(count)
        var gatedCount = 0
        for (i in 0 until count) {
            val dx = samples[i * 4 + 2] - medX
            val dy = samples[i * 4 + 3] - medY
            if (abs(dx) <= MEDIAN_GATE_PX && abs(dy) <= MEDIAN_GATE_PX) gated[gatedCount++] = i
        }
        if (gatedCount < MIN_FIT_SAMPLES) return clampDelta(translationOnly, width, height)

        var fit = leastSquares(samples, gated, gatedCount, width, height)
            ?: return clampDelta(translationOnly, width, height)
        val residuals = FloatArray(gatedCount)
        for (j in 0 until gatedCount) {
            val i = gated[j]
            val cx = samples[i * 4] - width / 2f
            val cy = samples[i * 4 + 1] - height / 2f
            val fx = fit[0] * cx + fit[1] * cy + fit[2]
            val fy = fit[3] * cx + fit[4] * cy + fit[5]
            residuals[j] = hypot(samples[i * 4 + 2] - fx, samples[i * 4 + 3] - fy)
        }
        val medR = median(residuals, gatedCount)
        val threshold = maxOf(MIN_RESIDUAL_PX, RESIDUAL_MEDIAN_FACTOR * medR)
        val kept = IntArray(gatedCount)
        var keptCount = 0
        for (j in 0 until gatedCount) if (residuals[j] <= threshold) kept[keptCount++] = gated[j]
        if (keptCount >= MIN_FIT_SAMPLES && keptCount < gatedCount) {
            fit = leastSquares(samples, kept, keptCount, width, height) ?: fit
        }

        val m11 = 1f + fit[0]
        val m12 = fit[1]
        val m21 = fit[3]
        val m22 = 1f + fit[4]
        val theta = atan2(m21 - m12, m11 + m22)
        val scale = hypot(m11 + m22, m21 - m12) / 2f
        val delta = MotionDelta(fit[2], fit[5], theta, if (scale > 0.05f) ln(scale) else 0f)
        return clampDelta(delta, width, height)
    }

    private fun leastSquares(samples: FloatArray, indices: IntArray, n: Int, width: Int, height: Int): FloatArray? {
        var sxx = 0.0; var sxy = 0.0; var syy = 0.0; var sx = 0.0; var sy = 0.0
        var sxdx = 0.0; var sydx = 0.0; var sdx = 0.0
        var sxdy = 0.0; var sydy = 0.0; var sdy = 0.0
        val cx0 = width / 2.0
        val cy0 = height / 2.0
        for (j in 0 until n) {
            val i = indices[j] * 4
            val cx = samples[i] - cx0
            val cy = samples[i + 1] - cy0
            val dx = samples[i + 2].toDouble()
            val dy = samples[i + 3].toDouble()
            sxx += cx * cx; sxy += cx * cy; syy += cy * cy; sx += cx; sy += cy
            sxdx += cx * dx; sydx += cy * dx; sdx += dx
            sxdy += cx * dy; sydy += cy * dy; sdy += dy
        }
        val a = solve3(sxx, sxy, sx, sxy, syy, sy, sx, sy, n.toDouble(), sxdx, sydx, sdx) ?: return null
        val b = solve3(sxx, sxy, sx, sxy, syy, sy, sx, sy, n.toDouble(), sxdy, sydy, sdy) ?: return null
        return floatArrayOf(a[0].toFloat(), a[1].toFloat(), a[2].toFloat(), b[0].toFloat(), b[1].toFloat(), b[2].toFloat())
    }

    private fun solve3(
        a11: Double, a12: Double, a13: Double,
        a21: Double, a22: Double, a23: Double,
        a31: Double, a32: Double, a33: Double,
        b1: Double, b2: Double, b3: Double,
    ): DoubleArray? {
        val det = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)
        if (abs(det) < 1e-9) return null
        val x = (b1 * (a22 * a33 - a23 * a32) - a12 * (b2 * a33 - a23 * b3) + a13 * (b2 * a32 - a22 * b3)) / det
        val y = (a11 * (b2 * a33 - a23 * b3) - b1 * (a21 * a33 - a23 * a31) + a13 * (a21 * b3 - b2 * a31)) / det
        val z = (a11 * (a22 * b3 - b2 * a32) - a12 * (a21 * b3 - b2 * a31) + b1 * (a21 * a32 - a22 * a31)) / det
        return doubleArrayOf(x, y, z)
    }

    private fun clampDelta(d: MotionDelta, width: Int, height: Int): MotionDelta {
        val maxT = 0.2f * minOf(width, height)
        val len = hypot(d.tx, d.ty)
        val s = if (len > maxT) maxT / len else 1f
        return MotionDelta(
            d.tx * s, d.ty * s,
            d.theta.coerceIn(-MAX_FRAME_THETA, MAX_FRAME_THETA),
            d.logScale.coerceIn(-MAX_FRAME_LOG_SCALE, MAX_FRAME_LOG_SCALE),
        )
    }

    private fun medianOf(samples: FloatArray, count: Int, component: Int): Float {
        val v = FloatArray(count) { samples[it * 4 + component] }
        return median(v, count)
    }

    private fun median(values: FloatArray, count: Int): Float {
        val v = values.copyOf(count)
        v.sort()
        return if (count % 2 == 1) v[count / 2] else (v[count / 2 - 1] + v[count / 2]) / 2f
    }

    /**
     * Centred Gaussian smoothing of one trajectory component. Off the ends, the signal is
     * linearly extrapolated so a steady pan stays a ramp instead of bending toward a
     * repeated edge value. The slope at each end is a least-squares fit over one window
     * of samples, not the two neighbouring points: a 2-point slope treats the start of
     * a shake as a pan and blows up the correction at the clip ends.
     */
    fun smooth(values: FloatArray, window: Int): FloatArray {
        val n = values.size
        if (n < 3 || window <= 1) return values.copyOf()
        val radius = window / 2
        val sigma = maxOf(1f, window / 4f)
        val kernel = FloatArray(2 * radius + 1) { i ->
            val d = (i - radius).toFloat()
            exp(-(d * d) / (2f * sigma * sigma))
        }
        val fit = minOf(n, maxOf(2, 2 * radius + 1))
        val (aL, bL) = edgeLine(values, 0, fit)
        val (aR, bR) = edgeLine(values, n - fit, n)
        val out = FloatArray(n)
        for (i in 0 until n) {
            var acc = 0f
            var wsum = 0f
            for (k in -radius..radius) {
                val w = kernel[k + radius]
                acc += extrapolate(values, i + k, aL, bL, aR, bR) * w
                wsum += w
            }
            out[i] = acc / wsum
        }
        return out
    }

    /** Least-squares line y = a + b · i over values[from, to). */
    internal fun edgeLine(values: FloatArray, from: Int, to: Int): Pair<Float, Float> {
        val n = (to - from).coerceAtLeast(0)
        if (n <= 0) return 0f to 0f
        if (n == 1) return values[from] to 0f
        var sumI = 0.0
        var sumY = 0.0
        var sumII = 0.0
        var sumIY = 0.0
        for (i in from until to) {
            val y = values[i].toDouble()
            sumI += i
            sumY += y
            sumII += i.toDouble() * i
            sumIY += i * y
        }
        val det = n * sumII - sumI * sumI
        if (abs(det) < 1e-9) return values[from] to 0f
        val b = (n * sumIY - sumI * sumY) / det
        val a = (sumY - b * sumI) / n
        return a.toFloat() to b.toFloat()
    }

    /** Linear extrapolation past the ends using the window-fitted edge lines. */
    internal fun extrapolate(
        values: FloatArray,
        index: Int,
        aLeft: Float,
        bLeft: Float,
        aRight: Float,
        bRight: Float,
    ): Float {
        val n = values.size
        if (n == 0) return 0f
        return when {
            index in 0 until n -> values[index]
            index < 0 -> aLeft + bLeft * index
            else -> aRight + bRight * index
        }
    }

    private fun smoothWindow(sourceFps: Float, seconds: Float): Int {
        var window = (sourceFps * seconds).roundToInt().coerceIn(1, 241)
        if (window % 2 == 0) window += 1
        return window
    }

    /**
     * Builds one sampling matrix per source frame from the per-pair similarity [deltas].
     * Increments are **composed** as similarities about the frame centre (not added as
     * independent scalars), the cumulative path is Gaussian-smoothed, and the correction
     * Δ = smoothed − original is turned into a sampling matrix that rotates in **pixel**
     * space (so a 16:9 frame is not sheared by a UV-space rotation).
     */
    fun buildSimilarityWarps(
        deltas: List<MotionDelta>,
        sourceFps: Float,
        width: Int,
        height: Int,
        smoothSeconds: Float = StabilizeSmooth.DEFAULT.seconds,
    ): List<StabWarp.Matrix> {
        val frames = deltas.size + 1
        val tx = FloatArray(frames)
        val ty = FloatArray(frames)
        val th = FloatArray(frames)
        val ls = FloatArray(frames)
        var cTx = 0f
        var cTy = 0f
        var cTh = 0f
        var cLs = 0f
        for (i in deltas.indices) {
            val d = deltas[i]
            val s = exp(d.logScale)
            val c = cos(d.theta)
            val sn = sin(d.theta)
            // T_new = δ ∘ T_old, with each T(s,θ,t): p' = s R_θ (p − c) + c + t.
            // Then t_new = s_δ R_δ t_old + t_δ, θ and log-scale add.
            val nTx = s * (c * cTx - sn * cTy) + d.tx
            val nTy = s * (sn * cTx + c * cTy) + d.ty
            cTx = nTx
            cTy = nTy
            cTh += d.theta
            cLs += d.logScale
            tx[i + 1] = cTx
            ty[i + 1] = cTy
            th[i + 1] = cTh
            ls[i + 1] = cLs
        }
        val window = smoothWindow(sourceFps, smoothSeconds)
        val stx = smooth(tx, window)
        val sty = smooth(ty, window)
        val sth = smooth(th, window)
        val sls = smooth(ls, window)
        return List(frames) { i ->
            val correction = MotionDelta(stx[i] - tx[i], sty[i] - ty[i], sth[i] - th[i], sls[i] - ls[i])
            var scale = 1f
            var matrix = warpMatrix(correction, width, height)
            var tries = 0
            while (!cornersInside(matrix) && tries < MAX_SHRINK_TRIES) {
                scale *= SHRINK_STEP
                matrix = warpMatrix(correction * scale, width, height)
                tries++
            }
            if (!cornersInside(matrix)) matrix = warpMatrix(MotionDelta.ZERO, width, height)
            StabWarp.Matrix(matrix)
        }
    }

    /**
     * The sampling matrix for one frame, in stored-frame UV (v up).
     *
     * In pixel space: source = centre + k · R(−Δθ) · (output − centre) − Δt,
     * with k = [CROP_KEEP] · exp(−Δ log-scale). [correction] is Δ = smoothed − original
     * of the **content** path, so −Δt is the right sampling shift. Rotation is applied in
     * pixel space, then converted to UV, so it stays a rotation on a non-square frame.
     */
    fun warpMatrix(correction: MotionDelta, width: Int, height: Int): FloatArray {
        val theta = -correction.theta
        val k = CROP_KEEP * exp(-correction.logScale)
        val cos = cos(theta)
        val sin = sin(theta)
        val w = width.toFloat()
        val h = height.toFloat()
        val txN = -correction.tx / w
        val tyN = -correction.ty / h
        // su = 0.5 + k (cos (u−0.5) − sin (v−0.5) h/w) + txN
        // sv = 0.5 + k (sin (u−0.5) w/h + cos (v−0.5)) + tyN
        val m0 = k * cos
        val m1 = k * sin * w / h
        val m4 = -k * sin * h / w
        val m5 = k * cos
        val m = FloatArray(16)
        m[0] = m0
        m[1] = m1
        m[4] = m4
        m[5] = m5
        m[10] = 1f
        m[12] = 0.5f - 0.5f * m0 - 0.5f * m4 + txN
        m[13] = 0.5f - 0.5f * m1 - 0.5f * m5 + tyN
        m[15] = 1f
        return m
    }

    /** Applies a 4x4 texture matrix (with a perspective divide by w) to a UV point. */
    fun transformUv(matrix: FloatArray, u: Float, v: Float): Pair<Float, Float> {
        val x = matrix[0] * u + matrix[4] * v + matrix[12]
        val y = matrix[1] * u + matrix[5] * v + matrix[13]
        val w = matrix[3] * u + matrix[7] * v + matrix[15]
        return if (abs(w) > 1e-8f) (x / w) to (y / w) else x to y
    }

    /** True when the four output corners sample inside the source frame under matrix [m]. */
    fun cornersInside(m: FloatArray): Boolean {
        for (u in floatArrayOf(0f, 1f)) {
            for (v in floatArrayOf(0f, 1f)) {
                val (su, sv) = transformUv(m, u, v)
                if (su < -EPS || su > 1f + EPS || sv < -EPS || sv > 1f + EPS) return false
            }
        }
        return true
    }

    // ---- Homography ----

    /**
     * Robust 3x3 homography that maps (x, y) → (x+dx, y+dy) in stored-frame pixels.
     * RANSAC with a normalized DLT, then a refit on inliers. Null when it cannot be estimated;
     * the caller should fall back to a similarity.
     */
    fun fitHomography(samples: FloatArray, count: Int, width: Int, height: Int, random: Random = Random.Default): FloatArray? {
        if (count < 4) return null
        val idx = IntArray(count) { it }
        var bestH: FloatArray? = null
        var bestInliers = 0
        val src = FloatArray(8)
        val dst = FloatArray(8)
        val iterations = minOf(80, 8 + count)
        repeat(iterations) {
            // Four distinct random correspondences.
            for (k in 0 until 4) {
                val j = k + random.nextInt(count - k)
                val tmp = idx[k]; idx[k] = idx[j]; idx[j] = tmp
            }
            for (k in 0 until 4) {
                val i = idx[k] * 4
                src[k * 2] = samples[i]
                src[k * 2 + 1] = samples[i + 1]
                dst[k * 2] = samples[i] + samples[i + 2]
                dst[k * 2 + 1] = samples[i + 1] + samples[i + 3]
            }
            val h = normalizedDlt(src, dst, 4) ?: return@repeat
            var inliers = 0
            for (n in 0 until count) {
                val i = n * 4
                val (px, py) = applyH(h, samples[i], samples[i + 1])
                if (hypot(px - (samples[i] + samples[i + 2]), py - (samples[i + 1] + samples[i + 3])) <= HOMOGRAPHY_INLIER_PX) {
                    inliers++
                }
            }
            if (inliers > bestInliers) {
                bestInliers = inliers
                bestH = h
            }
        }
        val seed = bestH ?: return null
        if (bestInliers < 4) return null
        val inSrc = FloatArray(bestInliers * 2)
        val inDst = FloatArray(bestInliers * 2)
        var w = 0
        for (n in 0 until count) {
            val i = n * 4
            val (px, py) = applyH(seed, samples[i], samples[i + 1])
            if (hypot(px - (samples[i] + samples[i + 2]), py - (samples[i + 1] + samples[i + 3])) <= HOMOGRAPHY_INLIER_PX) {
                inSrc[w * 2] = samples[i]
                inSrc[w * 2 + 1] = samples[i + 1]
                inDst[w * 2] = samples[i] + samples[i + 2]
                inDst[w * 2 + 1] = samples[i + 1] + samples[i + 3]
                w++
            }
        }
        return normalizedDlt(inSrc, inDst, w)
    }

    /** Normalized Direct Linear Transform for n ≥ 4 point pairs, in pixel coordinates. */
    fun normalizedDlt(src: FloatArray, dst: FloatArray, n: Int): FloatArray? {
        if (n < 4) return null
        var sxs = 0.0; var sys = 0.0; var sxd = 0.0; var syd = 0.0
        for (i in 0 until n) {
            sxs += src[i * 2]; sys += src[i * 2 + 1]
            sxd += dst[i * 2]; syd += dst[i * 2 + 1]
        }
        val mxS = sxs / n; val myS = sys / n
        val mxD = sxd / n; val myD = syd / n
        var distS = 0.0; var distD = 0.0
        for (i in 0 until n) {
            distS += hypot(src[i * 2] - mxS, src[i * 2 + 1] - myS)
            distD += hypot(dst[i * 2] - mxD, dst[i * 2 + 1] - myD)
        }
        if (distS < 1e-6 || distD < 1e-6) return null
        val scaleS = sqrt(2.0) * n / distS
        val scaleD = sqrt(2.0) * n / distD
        // A is 2n x 9. Solve A h = 0 by the eigenvector of AᵀA with the smallest eigenvalue
        // (power iteration on (AᵀA + εI)⁻¹ would be heavier; we use Jacobi on the 9x9).
        val a = Array(2 * n) { DoubleArray(9) }
        for (i in 0 until n) {
            val xs = (src[i * 2] - mxS) * scaleS
            val ys = (src[i * 2 + 1] - myS) * scaleS
            val xd = (dst[i * 2] - mxD) * scaleD
            val yd = (dst[i * 2 + 1] - myD) * scaleD
            val r1 = i * 2
            val r2 = r1 + 1
            a[r1][0] = -xs; a[r1][1] = -ys; a[r1][2] = -1.0
            a[r1][6] = xd * xs; a[r1][7] = xd * ys; a[r1][8] = xd
            a[r2][3] = -xs; a[r2][4] = -ys; a[r2][5] = -1.0
            a[r2][6] = yd * xs; a[r2][7] = yd * ys; a[r2][8] = yd
        }
        val ata = Array(9) { DoubleArray(9) }
        for (r in 0 until 2 * n) {
            for (i in 0 until 9) for (j in 0 until 9) ata[i][j] += a[r][i] * a[r][j]
        }
        val hNorm = smallestEigenvector9(ata) ?: return null
        val hn = FloatArray(9) { hNorm[it].toFloat() }
        // Denormalize: H = Tdst⁻¹ Hn Tsrc
        val tSrc = floatArrayOf(
            scaleS.toFloat(), 0f, (-scaleS * mxS).toFloat(),
            0f, scaleS.toFloat(), (-scaleS * myS).toFloat(),
            0f, 0f, 1f,
        )
        val tDstInv = floatArrayOf(
            (1.0 / scaleD).toFloat(), 0f, mxD.toFloat(),
            0f, (1.0 / scaleD).toFloat(), myD.toFloat(),
            0f, 0f, 1f,
        )
        return mul3(tDstInv, mul3(hn, tSrc))
    }

    fun applyH(h: FloatArray, x: Float, y: Float): Pair<Float, Float> {
        val w = h[6] * x + h[7] * y + h[8]
        val inv = if (abs(w) > 1e-8f) 1f / w else 1f
        return (h[0] * x + h[1] * y + h[2]) * inv to (h[3] * x + h[4] * y + h[5]) * inv
    }

    fun mul3(a: FloatArray, b: FloatArray): FloatArray {
        val o = FloatArray(9)
        for (r in 0..2) for (c in 0..2) {
            o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
        }
        return o
    }

    fun invert3(h: FloatArray): FloatArray? {
        val a = h[0].toDouble(); val b = h[1].toDouble(); val c = h[2].toDouble()
        val d = h[3].toDouble(); val e = h[4].toDouble(); val f = h[5].toDouble()
        val g = h[6].toDouble(); val hh = h[7].toDouble(); val i = h[8].toDouble()
        val det = a * (e * i - f * hh) - b * (d * i - f * g) + c * (d * hh - e * g)
        if (abs(det) < 1e-12) return null
        val inv = 1.0 / det
        return floatArrayOf(
            ((e * i - f * hh) * inv).toFloat(), ((c * hh - b * i) * inv).toFloat(), ((b * f - c * e) * inv).toFloat(),
            ((f * g - d * i) * inv).toFloat(), ((a * i - c * g) * inv).toFloat(), ((c * d - a * f) * inv).toFloat(),
            ((d * hh - e * g) * inv).toFloat(), ((b * g - a * hh) * inv).toFloat(), ((a * e - b * d) * inv).toFloat(),
        )
    }

    /** Jacobi eigen-decomposition: returns the eigenvector for the smallest eigenvalue of a 9x9 symmetric matrix. */
    internal fun smallestEigenvector9(ata: Array<DoubleArray>): DoubleArray? {
        val n = 9
        val a = Array(n) { r -> ata[r].copyOf() }
        val v = Array(n) { r -> DoubleArray(n) { c -> if (r == c) 1.0 else 0.0 } }
        // 9x9 has 36 off-diagonal pairs; a handful of sweeps is enough once the
        // largest off-diagonal has been driven down. 48 rotations was not always
        // enough for a well-conditioned 4-point DLT.
        repeat(400) {
            var p = 0; var q = 1; var best = abs(a[0][1])
            for (i in 0 until n) for (j in i + 1 until n) {
                val x = abs(a[i][j])
                if (x > best) { best = x; p = i; q = j }
            }
            if (best < 1e-14) return@smallestEigenvector9 run {
                finishEigenvector(a, v)
            }
            val app = a[p][p]; val aqq = a[q][q]; val apq = a[p][q]
            val tau = (aqq - app) / (2.0 * apq)
            val t = if (tau >= 0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c
            for (k in 0 until n) {
                if (k != p && k != q) {
                    val akp = a[k][p]; val akq = a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[p][k] = a[k][p]
                    a[k][q] = s * akp + c * akq
                    a[q][k] = a[k][q]
                }
                val vkp = v[k][p]; val vkq = v[k][q]
                v[k][p] = c * vkp - s * vkq
                v[k][q] = s * vkp + c * vkq
            }
            a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq
            a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq
            a[p][q] = 0.0
            a[q][p] = 0.0
        }
        return finishEigenvector(a, v)
    }

    private fun finishEigenvector(a: Array<DoubleArray>, v: Array<DoubleArray>): DoubleArray? {
        val n = 9
        var minI = 0
        for (i in 1 until n) if (a[i][i] < a[minI][minI]) minI = i
        val ev = DoubleArray(n) { v[it][minI] }
        var norm = 0.0
        for (x in ev) norm += x * x
        if (norm < 1e-18) return null
        val inv = 1.0 / sqrt(norm)
        // Fix sign so H_22 (ev[8]) stays positive when possible.
        val s = if (ev[8] < 0) -inv else inv
        for (i in 0 until n) ev[i] *= s
        return ev
    }

    /**
     * Cumulative composition of per-pair homographies (pixel space), Gaussian smoothing of the
     * four frame-corner trajectories, a refit of the smoothed mapping, and a sampling matrix
     * H_cum · H_smooth⁻¹ composed with the centre crop, converted to UV.
     */
    fun buildHomographyWarps(
        increments: List<FloatArray>,
        sourceFps: Float,
        width: Int,
        height: Int,
        smoothSeconds: Float = StabilizeSmooth.DEFAULT.seconds,
    ): List<StabWarp.Matrix> {
        val frames = increments.size + 1
        val path = Array(frames) { identity3() }
        for (i in increments.indices) path[i + 1] = mul3(increments[i], path[i])
        val corners = arrayOf(0f to 0f, width.toFloat() to 0f, width.toFloat() to height.toFloat(), 0f to height.toFloat())
        val xs = Array(4) { FloatArray(frames) }
        val ys = Array(4) { FloatArray(frames) }
        for (f in 0 until frames) for (c in 0 until 4) {
            val (x, y) = applyH(path[f], corners[c].first, corners[c].second)
            xs[c][f] = x
            ys[c][f] = y
        }
        val window = smoothWindow(sourceFps, smoothSeconds)
        val sxs = xs.map { smooth(it, window) }
        val sys = ys.map { smooth(it, window) }
        val crop = cropHomography(width, height, CROP_KEEP)
        return List(frames) { f ->
            val src = FloatArray(8)
            val dst = FloatArray(8)
            for (c in 0 until 4) {
                // H_smooth maps canonical (frame-0) corners to the smoothed positions.
                src[c * 2] = corners[c].first
                src[c * 2 + 1] = corners[c].second
                dst[c * 2] = sxs[c][f]
                dst[c * 2 + 1] = sys[c][f]
            }
            val hSmooth = normalizedDlt(src, dst, 4) ?: path[f]
            val hInv = invert3(hSmooth)
            val hSample = if (hInv != null) mul3(path[f], hInv) else identity3()
            var k = CROP_KEEP
            var hFinal = mul3(hSample, cropHomography(width, height, k))
            var tries = 0
            var tex = homographyToTexMatrix(hFinal, width, height)
            while (!cornersInside(tex) && tries < MAX_SHRINK_TRIES) {
                k *= SHRINK_STEP
                hFinal = mul3(hSample, cropHomography(width, height, k))
                tex = homographyToTexMatrix(hFinal, width, height)
                tries++
            }
            if (!cornersInside(tex)) tex = homographyToTexMatrix(crop, width, height)
            StabWarp.Matrix(tex)
        }
    }

    fun identity3() = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

    /** Uniform zoom about the frame centre, in pixel space. */
    fun cropHomography(width: Int, height: Int, k: Float): FloatArray {
        val cx = width / 2f
        val cy = height / 2f
        // p' = c + k (p − c) = k p + (1−k) c
        return floatArrayOf(k, 0f, (1f - k) * cx, 0f, k, (1f - k) * cy, 0f, 0f, 1f)
    }

    /**
     * Embeds a pixel-space 3x3 homography as a 4x4 UV texture matrix. Sampling does
     * `uv' = (H_uv · (u, v, 1)).xy / w`.
     */
    fun homographyToTexMatrix(hPix: FloatArray, width: Int, height: Int): FloatArray {
        val w = width.toFloat()
        val h = height.toFloat()
        // H_uv = S H_pix S⁻¹, S = diag(1/w, 1/h, 1)
        val s = floatArrayOf(1f / w, 0f, 0f, 0f, 1f / h, 0f, 0f, 0f, 1f)
        val sInv = floatArrayOf(w, 0f, 0f, 0f, h, 0f, 0f, 0f, 1f)
        val huv = mul3(s, mul3(hPix, sInv))
        val m = FloatArray(16)
        m[0] = huv[0]; m[4] = huv[1]; m[12] = huv[2]
        m[1] = huv[3]; m[5] = huv[4]; m[13] = huv[5]
        m[3] = huv[6]; m[7] = huv[7]; m[15] = huv[8]
        m[10] = 1f
        return m
    }

    // ---- Mesh ----

    /**
     * Per-node content displacement (pixels, y up) for a ([cols]+1) by ([rows]+1) grid,
     * from the same (x, y, dx, dy) samples. Each node takes the median of nearby samples.
     */
    fun fitMeshDeltas(samples: FloatArray, count: Int, width: Int, height: Int, cols: Int = MESH_COLS, rows: Int = MESH_ROWS): FloatArray {
        val nx = cols + 1
        val ny = rows + 1
        val out = FloatArray(nx * ny * 2)
        if (count <= 0) return out
        val cellW = width.toFloat() / cols
        val cellH = height.toFloat() / rows
        val radius = hypot(cellW, cellH)
        for (jy in 0 until ny) for (ix in 0 until nx) {
            val px = ix * cellW
            val py = jy * cellH
            var n = 0
            val dxs = FloatArray(count)
            val dys = FloatArray(count)
            for (s in 0 until count) {
                val x = samples[s * 4]
                val y = samples[s * 4 + 1]
                if (hypot(x - px, y - py) <= radius) {
                    dxs[n] = samples[s * 4 + 2]
                    dys[n] = samples[s * 4 + 3]
                    n++
                }
            }
            val i = (jy * nx + ix) * 2
            if (n > 0) {
                out[i] = median(dxs, n)
                out[i + 1] = median(dys, n)
            }
        }
        fillMeshHoles(out, nx, ny)
        return out
    }

    private fun fillMeshHoles(d: FloatArray, nx: Int, ny: Int) {
        // Any node with no samples still holds 0,0. Spread neighbours a few times so
        // isolated holes pick up the surrounding field, without inventing global motion.
        repeat(3) {
            val copy = d.copyOf()
            for (jy in 0 until ny) for (ix in 0 until nx) {
                val i = (jy * nx + ix) * 2
                if (copy[i] != 0f || copy[i + 1] != 0f) continue
                var sx = 0f; var sy = 0f; var n = 0
                for (oy in -1..1) for (ox in -1..1) {
                    if (ox == 0 && oy == 0) continue
                    val x = ix + ox; val y = jy + oy
                    if (x !in 0 until nx || y !in 0 until ny) continue
                    val j = (y * nx + x) * 2
                    if (copy[j] == 0f && copy[j + 1] == 0f) continue
                    sx += copy[j]; sy += copy[j + 1]; n++
                }
                if (n > 0) {
                    d[i] = sx / n
                    d[i + 1] = sy / n
                }
            }
        }
    }

    /**
     * Accumulates per-frame mesh increments, smooths each node, and builds a source-UV mesh
     * for every frame, including the centre crop. Node coordinates are in pixels, y up.
     */
    fun buildMeshWarps(
        increments: List<FloatArray>,
        sourceFps: Float,
        width: Int,
        height: Int,
        cols: Int = MESH_COLS,
        rows: Int = MESH_ROWS,
        smoothSeconds: Float = StabilizeSmooth.DEFAULT.seconds,
    ): List<StabWarp.Mesh> {
        val nx = cols + 1
        val ny = rows + 1
        val nodes = nx * ny
        val frames = increments.size + 1
        val px = Array(nodes) { FloatArray(frames) }
        val py = Array(nodes) { FloatArray(frames) }
        // Path starts at the node's canonical position; increments add content displacement.
        for (j in 0 until ny) for (i in 0 until nx) {
            val n = j * nx + i
            px[n][0] = i * width.toFloat() / cols
            py[n][0] = j * height.toFloat() / rows
        }
        for (f in increments.indices) {
            val inc = increments[f]
            for (n in 0 until nodes) {
                px[n][f + 1] = px[n][f] + inc[n * 2]
                py[n][f + 1] = py[n][f] + inc[n * 2 + 1]
            }
        }
        val window = smoothWindow(sourceFps, smoothSeconds)
        val spx = px.map { smooth(it, window) }
        val spy = py.map { smooth(it, window) }
        val w = width.toFloat()
        val h = height.toFloat()
        val cx = 0.5f
        val cy = 0.5f
        return List(frames) { f ->
            var k = CROP_KEEP
            var uv = meshUv(px, py, spx, spy, f, nx, ny, w, h, k, cx, cy)
            var tries = 0
            while (!meshCornersInside(uv, nx, ny) && tries < MAX_SHRINK_TRIES) {
                k *= SHRINK_STEP
                uv = meshUv(px, py, spx, spy, f, nx, ny, w, h, k, cx, cy)
                tries++
            }
            if (!meshCornersInside(uv, nx, ny)) {
                uv = cropOnlyMesh(nx, ny, k = CROP_KEEP)
            }
            StabWarp.Mesh(cols, rows, uv)
        }
    }

    private fun meshUv(
        px: Array<FloatArray>, py: Array<FloatArray>,
        spx: List<FloatArray>, spy: List<FloatArray>,
        f: Int, nx: Int, ny: Int, w: Float, h: Float, k: Float, cx: Float, cy: Float,
    ): FloatArray {
        val uv = FloatArray(nx * ny * 2)
        for (j in 0 until ny) for (i in 0 until nx) {
            val n = j * nx + i
            // Output node UV after the centre crop, then sample at that location minus the
            // content-path correction (smoothed − original), matching the similarity sign.
            val ou = cx + k * (i / (nx - 1f) - cx)
            val ov = cy + k * (j / (ny - 1f) - cy)
            val corrU = (spx[n][f] - px[n][f]) / w
            val corrV = (spy[n][f] - py[n][f]) / h
            uv[n * 2] = ou - corrU
            uv[n * 2 + 1] = ov - corrV
        }
        return uv
    }

    private fun cropOnlyMesh(nx: Int, ny: Int, k: Float): FloatArray {
        val uv = FloatArray(nx * ny * 2)
        for (j in 0 until ny) for (i in 0 until nx) {
            val n = j * nx + i
            uv[n * 2] = 0.5f + k * (i / (nx - 1f) - 0.5f)
            uv[n * 2 + 1] = 0.5f + k * (j / (ny - 1f) - 0.5f)
        }
        return uv
    }

    private fun meshCornersInside(uv: FloatArray, nx: Int, ny: Int): Boolean {
        val corners = intArrayOf(0, nx - 1, (ny - 1) * nx, (ny - 1) * nx + nx - 1)
        for (c in corners) {
            val u = uv[c * 2]; val v = uv[c * 2 + 1]
            if (u < -EPS || u > 1f + EPS || v < -EPS || v > 1f + EPS) return false
        }
        return true
    }

    /** Bilinear sample of a source-UV mesh at output UV (u, v). */
    fun sampleMesh(mesh: StabWarp.Mesh, u: Float, v: Float): Pair<Float, Float> {
        val cols = mesh.cols
        val rows = mesh.rows
        val x = (u * cols).coerceIn(0f, cols.toFloat())
        val y = (v * rows).coerceIn(0f, rows.toFloat())
        val x0 = x.toInt().coerceIn(0, cols - 1)
        val y0 = y.toInt().coerceIn(0, rows - 1)
        val x1 = (x0 + 1).coerceAtMost(cols)
        val y1 = (y0 + 1).coerceAtMost(rows)
        val fx = x - x0
        val fy = y - y0
        val nx = cols + 1
        fun at(ix: Int, iy: Int): Pair<Float, Float> {
            val i = (iy * nx + ix) * 2
            return mesh.uv[i] to mesh.uv[i + 1]
        }
        val a = at(x0, y0); val b = at(x1, y0); val c = at(x0, y1); val d = at(x1, y1)
        val su = (1 - fx) * (1 - fy) * a.first + fx * (1 - fy) * b.first + (1 - fx) * fy * c.first + fx * fy * d.first
        val sv = (1 - fx) * (1 - fy) * a.second + fx * (1 - fy) * b.second + (1 - fx) * fy * c.second + fx * fy * d.second
        return su to sv
    }

    private const val MIN_FIT_SAMPLES = 12
    private const val MEDIAN_GATE_PX = 20f
    private const val MIN_RESIDUAL_PX = 2.5f
    private const val RESIDUAL_MEDIAN_FACTOR = 2.5f
    private const val MAX_FRAME_THETA = 0.03f
    private const val MAX_FRAME_LOG_SCALE = 0.02f
    private const val MAX_SHRINK_TRIES = 16
    private const val SHRINK_STEP = 0.85f
    private const val EPS = 0.001f
    private const val HOMOGRAPHY_INLIER_PX = 3f
}
