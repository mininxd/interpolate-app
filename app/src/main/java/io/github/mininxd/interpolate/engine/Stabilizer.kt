package io.github.mininxd.interpolate.engine

import android.content.Context
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import io.github.mininxd.interpolate.engine.ai.AiFlowEstimator
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.coroutines.cancellation.CancellationException
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.roundToInt
import kotlin.math.sin

/** How camera shake is measured for the stabilization pass (Experimental). */
enum class StabilizeMethod { OFF, GPU, AI }

/**
 * One frame-to-frame camera-motion increment, and one cumulative trajectory sample: translation
 * in full-resolution pixels, rotation in radians, log scale. All in stored-frame coordinates
 * (x right, y up — the orientation of the textures in the frame ring).
 */
internal data class MotionDelta(val tx: Float, val ty: Float, val theta: Float, val logScale: Float) {
    operator fun plus(o: MotionDelta) = MotionDelta(tx + o.tx, ty + o.ty, theta + o.theta, logScale + o.logScale)
    operator fun minus(o: MotionDelta) = MotionDelta(tx - o.tx, ty - o.ty, theta - o.theta, logScale - o.logScale)
    operator fun times(s: Float) = MotionDelta(tx * s, ty * s, theta * s, logScale * s)

    companion object {
        val ZERO = MotionDelta(0f, 0f, 0f, 0f)
    }
}

/**
 * Trajectory maths for stabilization: robust similarity fit of a displacement field, Gaussian
 * smoothing of the cumulative camera path, and per-frame sampling matrices that warp each frame
 * from the original path onto the smoothed one.
 *
 * The sampling transform for frame i uses the correction Δi = smoothed_i − original_i (in
 * cumulative trajectory space): to first order the frame must be sampled with translation
 * −Δt, rotation −Δθ and scale exp(−Δ log-scale), on top of a fixed centre crop that keeps the
 * central [CROP_KEEP] of the frame, so warped edges never show. Corrections are additionally
 * shrunk until all four output corners sample inside the source frame.
 */
internal object StabilizationMath {
    /** Fraction of the frame that stays visible after stabilization (the rest is crop margin). */
    const val CROP_KEEP = 0.9f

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

        // Median gate: keep samples whose displacement is near the median displacement.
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
        // One outlier-rejection iteration: drop samples far from the fitted field, then refit.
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

        // Decompose M = I + A (A from the fit, on centre-relative coordinates) as a similarity.
        val m11 = 1f + fit[0]
        val m12 = fit[1]
        val m21 = fit[3]
        val m22 = 1f + fit[4]
        val theta = atan2(m21 - m12, m11 + m22)
        val scale = hypot(m11 + m22, m21 - m12) / 2f
        val delta = MotionDelta(fit[2], fit[5], theta, if (scale > 0.05f) ln(scale) else 0f)
        return clampDelta(delta, width, height)
    }

    /** Least-squares affine (dx = a·cx + b·cy + tx, dy = d·cx + e·cy + ty); null when singular. */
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

    /** Cramer's rule for a 3x3 system; null when (near-)singular. */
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
        v.sort()
        return if (count % 2 == 1) v[count / 2] else (v[count / 2 - 1] + v[count / 2]) / 2f
    }

    private fun median(values: FloatArray, count: Int): Float {
        val v = values.copyOf(count)
        v.sort()
        return if (count % 2 == 1) v[count / 2] else (v[count / 2 - 1] + v[count / 2]) / 2f
    }

    /** Centred Gaussian smoothing of one trajectory component; edges replicate the end values. */
    fun smooth(values: FloatArray, window: Int): FloatArray {
        val n = values.size
        if (n < 3 || window <= 1) return values.copyOf()
        val radius = window / 2
        val sigma = maxOf(1f, window / 4f)
        val kernel = FloatArray(2 * radius + 1) { i ->
            val d = (i - radius).toFloat()
            exp(-(d * d) / (2f * sigma * sigma))
        }
        val out = FloatArray(n)
        for (i in 0 until n) {
            var acc = 0f
            var wsum = 0f
            for (k in -radius..radius) {
                val j = (i + k).coerceIn(0, n - 1)
                val w = kernel[k + radius]
                acc += values[j] * w
                wsum += w
            }
            out[i] = acc / wsum
        }
        return out
    }

    /**
     * Builds one sampling matrix per source frame from the per-pair [deltas]: cumulative
     * trajectory, Gaussian smoothing over about one second ([sourceFps] frames), then the
     * correction per frame, shrunk until the warped corners stay inside the source frame.
     * Matrices are 4x4 column-major, in stored-frame UV space, for use as `uTexMatrix`.
     */
    fun buildWarps(deltas: List<MotionDelta>, sourceFps: Float, width: Int, height: Int): List<FloatArray> {
        val frames = deltas.size + 1
        val tx = FloatArray(frames)
        val ty = FloatArray(frames)
        val th = FloatArray(frames)
        val ls = FloatArray(frames)
        for (i in deltas.indices) {
            tx[i + 1] = tx[i] + deltas[i].tx
            ty[i + 1] = ty[i] + deltas[i].ty
            th[i + 1] = th[i] + deltas[i].theta
            ls[i + 1] = ls[i] + deltas[i].logScale
        }
        var window = sourceFps.roundToInt().coerceIn(1, 121)
        if (window % 2 == 0) window += 1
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
            matrix
        }
    }

    /**
     * The sampling matrix for one frame: source = centre + k · R(−Δθ) · (output − centre) − Δt,
     * with k = [CROP_KEEP] · exp(−Δ log-scale). [correction] is Δ = smoothed − original.
     */
    private fun warpMatrix(correction: MotionDelta, width: Int, height: Int): FloatArray {
        val theta = -correction.theta
        val k = CROP_KEEP * exp(-correction.logScale)
        val txN = -correction.tx / width
        val tyN = -correction.ty / height
        val cos = cos(theta)
        val sin = sin(theta)
        val m = FloatArray(16)
        m[0] = k * cos
        m[1] = k * sin
        m[4] = -k * sin
        m[5] = k * cos
        m[10] = 1f
        m[12] = 0.5f - 0.5f * k * cos + 0.5f * k * sin + txN
        m[13] = 0.5f - 0.5f * k * sin - 0.5f * k * cos + tyN
        m[15] = 1f
        return m
    }

    /** True when the four output corners sample inside the source frame under matrix [m]. */
    private fun cornersInside(m: FloatArray): Boolean {
        for (u in floatArrayOf(0f, 1f)) {
            for (v in floatArrayOf(0f, 1f)) {
                val su = m[0] * u + m[4] * v + m[12]
                val sv = m[1] * u + m[5] * v + m[13]
                if (su < -EPS || su > 1f + EPS || sv < -EPS || sv > 1f + EPS) return false
            }
        }
        return true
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
}

/**
 * Pass 1 of stabilization: decodes the input a second time on its own offscreen EGL context and
 * estimates the camera motion between consecutive frames, then turns the estimates into one
 * warp matrix per source frame (see [StabilizationMath]).
 *
 * GPU method: the pipeline's own block matching (LUMA_DOWN + MOTION_SEARCH + MOTION_SMOOTH at
 * 1/8 resolution), read back and fitted. AI method: frames are box-downscaled to the network
 * size, read back and run through [AiFlowEstimator]; the flow field is sampled on a grid and
 * fitted the same way. A pair whose estimation fails contributes zero motion instead of failing
 * the job.
 */
internal class StabilizationAnalyzer(
    private val context: Context,
    private val input: Uri,
    private val method: StabilizeMethod,
    private val flowNet: AiFlowEstimator?,
    private val onProgress: (Float) -> Unit,
    private val isCancelled: () -> Boolean,
) {
    fun analyze(sourceFps: Float): List<FloatArray> {
        check(method != StabilizeMethod.OFF) { "Analyzer called with stabilization off" }
        if (method == StabilizeMethod.AI) check(flowNet != null) { "AI stabilization needs a flow network" }
        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var egl: PbufferEgl? = null
        var surfaceTexture: SurfaceTexture? = null
        var decoderSurface: Surface? = null
        val callbackThread = HandlerThread("stabilize-frames").apply { start() }
        val targets = ArrayList<RenderTarget>()
        val programs = ArrayList<Int>()
        try {
            extractor.setDataSource(context, input, null)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
            } ?: throw IllegalArgumentException("No video track found")
            extractor.selectTrack(track)
            val format = extractor.getTrackFormat(track)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val srcW = format.getInteger(MediaFormat.KEY_WIDTH)
            val srcH = format.getInteger(MediaFormat.KEY_HEIGHT)
            val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) format.getLong(MediaFormat.KEY_DURATION) else 0L
            format.setInteger(MediaFormat.KEY_ROTATION, 0)

            val eglCore = PbufferEgl().also { egl = it }
            eglCore.makeCurrent()
            GLES20.glDisable(GLES20.GL_DEPTH_TEST)
            GLES20.glDisable(GLES20.GL_BLEND)
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 1)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)

            fun prog(fragment: String) = GlUtil.program(Shaders.VERTEX, fragment).also { programs += it }
            fun target(w: Int, h: Int) = RenderTarget(w, h).also { targets += it }
            val copyProgram = prog(Shaders.COPY_OES)
            val frame = target(srcW, srcH)

            val lowW = maxOf(8, srcW / Shaders.MOTION_SCALE)
            val lowH = maxOf(8, srcH / Shaders.MOTION_SCALE)
            val lumaProgram = if (method == StabilizeMethod.GPU) prog(Shaders.LUMA_DOWN) else 0
            val searchProgram = if (method == StabilizeMethod.GPU) prog(Shaders.MOTION_SEARCH) else 0
            val smoothProgram = if (method == StabilizeMethod.GPU) prog(Shaders.MOTION_SMOOTH) else 0
            val lumas = if (method == StabilizeMethod.GPU) arrayOf(target(lowW, lowH), target(lowW, lowH)) else emptyArray()
            val mvRaw = if (method == StabilizeMethod.GPU) target(lowW, lowH) else null
            val mvSmooth = if (method == StabilizeMethod.GPU) target(lowW, lowH) else null
            val mvBuffer = if (method == StabilizeMethod.GPU) {
                ByteBuffer.allocateDirect(lowW * lowH * 4).order(ByteOrder.nativeOrder())
            } else {
                null
            }

            val netW = flowNet?.width ?: 0
            val netH = flowNet?.height ?: 0
            val boxProgram = if (method == StabilizeMethod.AI) prog(Shaders.COPY_2D) else 0
            val smalls = if (method == StabilizeMethod.AI) arrayOf(target(netW, netH), target(netW, netH)) else emptyArray()
            val aiBuffer = if (method == StabilizeMethod.AI) {
                ByteBuffer.allocateDirect(netW * netH * 4).order(ByteOrder.nativeOrder())
            } else {
                null
            }

            val quad = GlUtil.floatBuffer(
                floatArrayOf(
                    -1f, -1f, 0f, 0f,
                    1f, -1f, 1f, 0f,
                    -1f, 1f, 0f, 1f,
                    1f, 1f, 1f, 1f,
                ),
            )
            val locations = HashMap<Long, Int>()
            fun loc(program: Int, name: String): Int {
                val key = (program.toLong() shl 32) xor name.hashCode().toLong()
                return locations.getOrPut(key) { GLES20.glGetUniformLocation(program, name) }
            }
            fun draw(program: Int, matrix: FloatArray = GlUtil.IDENTITY) {
                GLES20.glUniformMatrix4fv(loc(program, "uTexMatrix"), 1, false, matrix, 0)
                quad.position(0)
                GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 16, quad)
                GLES20.glEnableVertexAttribArray(0)
                quad.position(2)
                GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, 16, quad)
                GLES20.glEnableVertexAttribArray(1)
                GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            }
            fun bindTex(program: Int, name: String, unit: Int, texture: Int, external: Boolean = false) {
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
                GLES20.glBindTexture(
                    if (external) android.opengl.GLES11Ext.GL_TEXTURE_EXTERNAL_OES else GLES20.GL_TEXTURE_2D,
                    texture,
                )
                GLES20.glUniform1i(loc(program, name), unit)
            }

            val oesTexture = GlUtil.oesTexture()
            val waiter = FrameLatch()
            val st = SurfaceTexture(oesTexture)
            surfaceTexture = st
            st.setDefaultBufferSize(srcW, srcH)
            st.setOnFrameAvailableListener(waiter, Handler(callbackThread.looper))
            val surface = Surface(st)
            decoderSurface = surface

            val dec = MediaCodec.createDecoderByType(mime)
            decoder = dec
            dec.configure(format, surface, null, 0)
            dec.start()

            val info = MediaCodec.BufferInfo()
            val texMatrix = FloatArray(16)
            val deltas = ArrayList<MotionDelta>()
            var inputDone = false
            var decodeDone = false
            var havePrev = false
            var lastPts = Long.MIN_VALUE
            var missedFrames = 0
            var slot = 0
            var prevAiFrame: FloatArray? = null

            fun estimateGpu(): MotionDelta {
                val prev = lumas[1 - slot]
                val next = lumas[slot]
                mvRaw!!.bind()
                GLES20.glUseProgram(searchProgram)
                bindTex(searchProgram, "uPrev", 0, prev.texture)
                bindTex(searchProgram, "uNext", 1, next.texture)
                GLES20.glUniform2f(loc(searchProgram, "uTexel"), 1f / lowW, 1f / lowH)
                draw(searchProgram)
                mvSmooth!!.bind()
                GLES20.glUseProgram(smoothProgram)
                bindTex(smoothProgram, "uMv", 0, mvRaw.texture)
                GLES20.glUniform2f(loc(smoothProgram, "uTexel"), 1f / lowW, 1f / lowH)
                draw(smoothProgram)
                val buf = mvBuffer!!
                buf.clear()
                GLES20.glReadPixels(0, 0, lowW, lowH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
                GlUtil.check("stabilize readback")
                val samples = FloatArray(lowW * lowH * 4)
                var count = 0
                val sx = srcW.toFloat() / lowW
                val sy = srcH.toFloat() / lowH
                for (row in 0 until lowH) {
                    for (col in 0 until lowW) {
                        val i = (row * lowW + col) * 4
                        val err = (buf.get(i + 2).toInt() and 0xFF) / 255f
                        if (err > MAX_MATCH_ERROR) continue
                        // MOTION_SEARCH stores d with next(x) ≈ prev(x + d), in low-res texels;
                        // content therefore moves by −d. Readback row 0 is the frame bottom.
                        val dxLow = ((buf.get(i).toInt() and 0xFF) / 255f * 2f - 1f) * Shaders.SEARCH_RADIUS
                        val dyLow = ((buf.get(i + 1).toInt() and 0xFF) / 255f * 2f - 1f) * Shaders.SEARCH_RADIUS
                        samples[count * 4] = (col + 0.5f) * sx
                        samples[count * 4 + 1] = (row + 0.5f) * sy
                        samples[count * 4 + 2] = -dxLow * sx
                        samples[count * 4 + 3] = -dyLow * sy
                        count++
                    }
                }
                return StabilizationMath.fitSimilarity(samples, count, srcW, srcH)
            }

            fun readAiFrame(target: RenderTarget): FloatArray {
                val buf = aiBuffer!!
                target.bind()
                buf.clear()
                GLES20.glReadPixels(0, 0, netW, netH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
                GlUtil.check("stabilize AI readback")
                val out = FloatArray(netW * netH * 3)
                val inv = 1f / 255f
                for (y in 0 until netH) {
                    var s = (netH - 1 - y) * netW * 4 // GL rows are bottom-up; the network wants top-down
                    var d = y * netW * 3
                    repeat(netW) {
                        out[d] = (buf.get(s).toInt() and 0xFF) * inv
                        out[d + 1] = (buf.get(s + 1).toInt() and 0xFF) * inv
                        out[d + 2] = (buf.get(s + 2).toInt() and 0xFF) * inv
                        s += 4
                        d += 3
                    }
                }
                return out
            }

            fun estimateAi(prevFrame: FloatArray, curFrame: FloatArray): MotionDelta {
                val flow = flowNet!!.flow(prevFrame, curFrame)
                val step = AI_SAMPLE_STEP
                val cols = netW / step
                val rows = netH / step
                val samples = FloatArray(cols * rows * 4)
                var count = 0
                val sx = srcW.toFloat() / netW
                val sy = srcH.toFloat() / netH
                for (gy in 0 until rows) {
                    for (gx in 0 until cols) {
                        val px = gx * step + step / 2
                        val py = gy * step + step / 2
                        val fi = (py * netW + px) * 2
                        val dxNet = flow[fi]
                        val dyNet = flow[fi + 1]
                        if (abs(dxNet) > netW * MAX_FLOW_FRACTION || abs(dyNet) > netH * MAX_FLOW_FRACTION) continue
                        // Flow layout is top-down with dy positive downward; samples are in
                        // stored-frame coordinates (y up), so dy flips sign.
                        samples[count * 4] = (px + 0.5f) * sx
                        samples[count * 4 + 1] = srcH - (py + 0.5f) * sy
                        samples[count * 4 + 2] = dxNet * sx
                        samples[count * 4 + 3] = -dyNet * sy
                        count++
                    }
                }
                return StabilizationMath.fitSimilarity(samples, count, srcW, srcH)
            }

            while (!decodeDone) {
                if (isCancelled()) throw CancellationException("Cancelled")
                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val buf = dec.getInputBuffer(inIdx)!!
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            dec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val outIdx = dec.dequeueOutputBuffer(info, 10_000)
                if (outIdx >= 0) {
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val render = info.size != 0
                    val pts = info.presentationTimeUs
                    dec.releaseOutputBuffer(outIdx, render)
                    if (render) {
                        if (waiter.await(2_500)) {
                            missedFrames = 0
                            st.updateTexImage()
                            st.getTransformMatrix(texMatrix)
                            if (!havePrev || pts > lastPts) {
                                frame.bind()
                                GLES20.glUseProgram(copyProgram)
                                bindTex(copyProgram, "uTex", 0, oesTexture, external = true)
                                draw(copyProgram, texMatrix)
                                val delta = when (method) {
                                    StabilizeMethod.GPU -> {
                                        lumas[slot].bind()
                                        GLES20.glUseProgram(lumaProgram)
                                        bindTex(lumaProgram, "uTex", 0, frame.texture)
                                        GLES20.glUniform2f(loc(lumaProgram, "uSrcTexel"), 1f / srcW, 1f / srcH)
                                        draw(lumaProgram)
                                        if (havePrev) runCatching { estimateGpu() }
                                            .onFailure { Log.w(TAG, "GPU motion estimate failed", it) }
                                            .getOrElse { MotionDelta.ZERO } else null
                                    }
                                    StabilizeMethod.AI -> {
                                        val small = smalls[slot]
                                        small.bind()
                                        GLES20.glUseProgram(boxProgram)
                                        bindTex(boxProgram, "uTex", 0, frame.texture)
                                        GLES20.glUniform2f(loc(boxProgram, "uSrcTexel"), 1f / srcW, 1f / srcH)
                                        val spread = 0.25f * maxOf(
                                            srcW.toFloat() / netW,
                                            srcH.toFloat() / netH,
                                        ).coerceAtLeast(1f)
                                        GLES20.glUniform1f(loc(boxProgram, "uSpread"), spread)
                                        draw(boxProgram)
                                        val cur = readAiFrame(small)
                                        val prev = prevAiFrame
                                        prevAiFrame = cur
                                        if (havePrev && prev != null) runCatching { estimateAi(prev, cur) }
                                            .onFailure { Log.w(TAG, "AI flow estimate failed", it) }
                                            .getOrElse { MotionDelta.ZERO } else null
                                    }
                                    StabilizeMethod.OFF -> null
                                }
                                if (delta != null) deltas += delta
                                havePrev = true
                                lastPts = pts
                                slot = 1 - slot
                                if (durationUs > 0) {
                                    onProgress((pts.toFloat() / durationUs).coerceIn(0f, 1f))
                                }
                            }
                        } else if (++missedFrames > 8) {
                            throw IllegalStateException("Decoder stopped delivering frames")
                        }
                    }
                    if (eos) decodeDone = true
                }
            }
            if (!havePrev) throw IllegalStateException("The video has no decodable frames")
            return StabilizationMath.buildWarps(deltas, sourceFps, srcW, srcH)
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { decoderSurface?.release() }
            runCatching { surfaceTexture?.release() }
            targets.forEach { runCatching { it.release() } }
            programs.forEach { GLES20.glDeleteProgram(it) }
            runCatching { egl?.release() }
            runCatching { extractor.release() }
            callbackThread.quitSafely()
        }
    }

    private class FrameLatch : SurfaceTexture.OnFrameAvailableListener {
        private val lock = Object()
        private var available = false

        override fun onFrameAvailable(surfaceTexture: SurfaceTexture) {
            synchronized(lock) {
                available = true
                lock.notifyAll()
            }
        }

        fun await(timeoutMs: Long): Boolean = synchronized(lock) {
            val deadline = SystemClock.elapsedRealtime() + timeoutMs
            while (!available) {
                val remaining = deadline - SystemClock.elapsedRealtime()
                if (remaining <= 0) return false
                lock.wait(remaining)
            }
            available = false
            true
        }
    }

    /** Minimal EGL14 wrapper with a 1x1 pbuffer surface: the analysis pass needs no window. */
    private class PbufferEgl {
        private val display: EGLDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        private val context: EGLContext
        private val surface: EGLSurface

        init {
            check(display != EGL14.EGL_NO_DISPLAY) { "Unable to get EGL display" }
            val version = IntArray(2)
            check(EGL14.eglInitialize(display, version, 0, version, 1)) { "eglInitialize failed" }
            val attribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_NONE,
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val count = IntArray(1)
            check(EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, count, 0) && count[0] > 0) {
                "No RGBA8888 pbuffer EGL config"
            }
            val config = configs[0]!!
            context = EGL14.eglCreateContext(
                display, config, EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0,
            )
            check(context != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }
            surface = EGL14.eglCreatePbufferSurface(
                display, config,
                intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0,
            )
            check(surface != EGL14.EGL_NO_SURFACE) { "eglCreatePbufferSurface failed" }
        }

        fun makeCurrent() {
            check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "eglMakeCurrent failed" }
        }

        fun release() {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglReleaseThread()
            EGL14.eglTerminate(display)
        }
    }

    private companion object {
        const val TAG = "StabilizationAnalyzer"
        /** Block-matching texels with a worse match error than this are left out of the fit. */
        const val MAX_MATCH_ERROR = 0.30f
        /** AI flow samples are taken on a grid with this step, in network pixels. */
        const val AI_SAMPLE_STEP = 8
        /** Flow samples larger than this fraction of the network size are treated as garbage. */
        const val MAX_FLOW_FRACTION = 0.25f
    }
}
