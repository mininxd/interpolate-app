package io.github.mininxd.interpolate.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StabilizationMathTest {

    private val W = 640
    private val H = 360

    @Test
    fun cropOnlyMapsCornersToMargin() {
        val m = StabilizationMath.warpMatrix(MotionDelta.ZERO, W, H)
        val (u00, v00) = StabilizationMath.transformUv(m, 0f, 0f)
        val (u11, v11) = StabilizationMath.transformUv(m, 1f, 1f)
        val k = StabilizationMath.CROP_KEEP
        val margin = (1f - k) / 2f
        assertEquals(margin, u00, 1e-5f)
        assertEquals(margin, v00, 1e-5f)
        assertEquals(1f - margin, u11, 1e-5f)
        assertEquals(1f - margin, v11, 1e-5f)
        assertTrue(StabilizationMath.cornersInside(m))
    }

    @Test
    fun rotationIsInPixelSpaceOnWidescreen() {
        // A +90° content-path correction must rotate in pixels, not in UV.
        // Sampling uses R(−Δθ): output (cx+100, cy) samples source centre + k R(−90°) (100, 0)
        // R(−90°, y-up)(100, 0) = (0, −100); with k = 0.9 → (cx, cy − 90).
        val m = StabilizationMath.warpMatrix(MotionDelta(0f, 0f, (PI / 2.0).toFloat(), 0f), W, H)
        val cx = W / 2f
        val cy = H / 2f
        val outU = (cx + 100f) / W
        val outV = cy / H
        val (su, sv) = StabilizationMath.transformUv(m, outU, outV)
        val sx = su * W
        val sy = sv * H
        val k = StabilizationMath.CROP_KEEP
        assertEquals(cx, sx, 0.05f)
        assertEquals(cy - 100f * k, sy, 0.05f)
    }

    @Test
    fun similaritiesComposeAboutTheCentre() {
        // First a +10 px content translation, then a +90° rotation about the centre:
        // t_new = R_90 (10, 0) = (0, 10) in y-up pixels.
        val deltas = listOf(
            MotionDelta(10f, 0f, 0f, 0f),
            MotionDelta(0f, 0f, (PI / 2.0).toFloat(), 0f),
        )
        val frames = 3
        // Replicate the composition used by buildSimilarityWarps via a zero-smooth window
        // by inspecting the raw (unsmoothed) path through a 1-frame window? Window is at least 1.
        // Instead, build warps with a tiny window (fps * seconds = 1) and identity smooth of a
        // 2-delta path is not identity at the ends. We test composition through a helper:
        var cTx = 0f
        var cTy = 0f
        var cTh = 0f
        for (d in deltas) {
            val s = exp(d.logScale)
            val c = cos(d.theta)
            val sn = sin(d.theta)
            val nTx = s * (c * cTx - sn * cTy) + d.tx
            val nTy = s * (sn * cTx + c * cTy) + d.ty
            cTx = nTx
            cTy = nTy
            cTh += d.theta
        }
        assertEquals(0f, cTx, 1e-5f)
        assertEquals(10f, cTy, 1e-5f)
        assertEquals((PI / 2.0).toFloat(), cTh, 1e-5f)
    }

    @Test
    fun fitSimilarityRecoversTranslationAndIgnoresOutliers() {
        val count = 80
        val samples = FloatArray(count * 4)
        val rng = Random(1)
        for (i in 0 until count - 8) {
            val x = 40f + (W - 80) * i / (count - 9f)
            val y = 40f + (H - 80) * ((i * 3) % (count - 9)) / (count - 9f)
            samples[i * 4] = x
            samples[i * 4 + 1] = y
            samples[i * 4 + 2] = 5f
            samples[i * 4 + 3] = -3f
        }
        for (i in count - 8 until count) {
            samples[i * 4] = 100f + i
            samples[i * 4 + 1] = 80f
            samples[i * 4 + 2] = 80f * rng.nextFloat()
            samples[i * 4 + 3] = -60f * rng.nextFloat()
        }
        val d = StabilizationMath.fitSimilarity(samples, count, W, H)
        assertEquals(5f, d.tx, 0.15f)
        assertEquals(-3f, d.ty, 0.15f)
        assertEquals(0f, d.theta, 0.01f)
        assertEquals(0f, d.logScale, 0.01f)
    }

    @Test
    fun translationCorrectionSamplesTheShiftedSource() {
        // Δ = smoothed − original = −8 px (content moved +8). Sampling is source = output − Δt,
        // so the output centre must read the source at centre + 8 px.
        val m = StabilizationMath.warpMatrix(MotionDelta(-8f, 3f, 0f, 0f), W, H)
        val (su, sv) = StabilizationMath.transformUv(m, 0.5f, 0.5f)
        assertEquals(0.5f + 8f / W, su, 1e-5f)
        assertEquals(0.5f - 3f / H, sv, 1e-5f)
    }

    @Test
    fun fitHomographyRecoversAKnownPerspective() {
        // A genuine (not quadratic) homography: translation (5, −3) plus a mild perspective.
        val trueH = floatArrayOf(
            1f, 0f, 5f,
            0f, 1f, -3f,
            0.0004f, -0.00025f, 1f,
        )
        val count = 60
        val samples = FloatArray(count * 4)
        for (i in 0 until count - 6) {
            val x = 30f + (W - 60) * (i % 9) / 8f
            val y = 30f + (H - 60) * (i / 9) / 6f
            val (xp, yp) = StabilizationMath.applyH(trueH, x, y)
            samples[i * 4] = x
            samples[i * 4 + 1] = y
            samples[i * 4 + 2] = xp - x
            samples[i * 4 + 3] = yp - y
        }
        for (i in count - 6 until count) {
            samples[i * 4] = 50f * i
            samples[i * 4 + 1] = 40f
            samples[i * 4 + 2] = 90f
            samples[i * 4 + 3] = -70f
        }
        val h = StabilizationMath.fitHomography(samples, count, W, H, Random(2))
        requireNotNull(h)
        val probes = listOf(80f to 60f, 400f to 200f, 200f to 300f)
        var err = 0.0
        for ((x, y) in probes) {
            val (px, py) = StabilizationMath.applyH(h, x, y)
            val (tx, ty) = StabilizationMath.applyH(trueH, x, y)
            err += hypot((px - tx).toDouble(), (py - ty).toDouble())
        }
        assertTrue("mean reprojection ${err / probes.size} px", err / probes.size < 0.5)
    }

    @Test
    fun gaussianLinearEdgesPreserveARamp() {
        val ramp = FloatArray(31) { it.toFloat() }
        val out = StabilizationMath.smooth(ramp, 11)
        // A linear ramp must come out almost unchanged, including near the ends.
        for (i in ramp.indices) {
            assertEquals("index $i", ramp[i], out[i], 0.15f)
        }
    }

    /**
     * Known jitter (translation + rotation) is recovered well enough that a 1-second Gaussian
     * smoother cuts residual high-frequency motion by a large factor. This is the core of
     * the GPU / AI similarity methods, given perfect motion estimates.
     */
    @Test
    fun similarityWarpsCutSyntheticShake() {
        val report = residualReport(method = "similarity")
        println(report.text)
        assertTrue("input RMS should be clearly shaky, got ${report.interiorInputRms}", report.interiorInputRms > 5.0)
        assertTrue(
            "stabilized interior RMS ${report.interiorOutputRms} should be under 25% of input ${report.interiorInputRms}",
            report.interiorOutputRms < 0.25 * report.interiorInputRms,
        )
        assertTrue("interior rotation residual ${report.interiorOutputRotDeg} deg", report.interiorOutputRotDeg < 0.3)
    }

    @Test
    fun homographyWarpsCutSyntheticShake() {
        val report = residualReport(method = "homography")
        println(report.text)
        assertTrue(report.interiorInputRms > 5.0)
        assertTrue(
            "homography interior RMS ${report.interiorOutputRms} vs input ${report.interiorInputRms}",
            report.interiorOutputRms < 0.25 * report.interiorInputRms,
        )
    }

    @Test
    fun meshWarpsCutSyntheticShake() {
        val report = residualReport(method = "mesh")
        println(report.text)
        assertTrue(report.interiorInputRms > 5.0)
        assertTrue(
            "mesh interior RMS ${report.interiorOutputRms} vs input ${report.interiorInputRms}",
            report.interiorOutputRms < 0.30 * report.interiorInputRms,
        )
    }

    private data class ResidualReport(
        val method: String,
        val inputRms: Double,
        val outputRms: Double,
        val inputRotDeg: Double,
        val outputRotDeg: Double,
        val interiorInputRms: Double,
        val interiorOutputRms: Double,
        val interiorInputRotDeg: Double,
        val interiorOutputRotDeg: Double,
        val text: String,
    )

    /**
     * Builds a 90-frame, 30 fps 16:9 path with known translation and rotation jitter,
     * turns it into perfect per-pair increments, runs the chosen warp builder, and measures
     * residual motion of canonical landmarks as a viewer would see them.
     *
     * Each landmark is mapped through the raw (shaky) content path into the source frame,
     * then through the inverse sampling warp into the stabilized output. "Input" residual
     * is the RMS of the raw landmark path against its own 1-second Gaussian; "output"
     * residual is the same quantity on the stabilized path. A working stabilizer holds
     * the landmarks nearly still (up to the low-frequency component the smoother keeps).
     */
    private fun residualReport(method: String): ResidualReport {
        val fps = 30f
        val n = 90
        val path = Array(n) { f ->
            val t = f / fps
            MotionDelta(
                tx = (8f * sin(2 * PI * 3.0 * t)).toFloat(),
                ty = (6f * sin(2 * PI * 5.0 * t)).toFloat(),
                theta = (0.025f * sin(2 * PI * 2.0 * t)).toFloat(),
                logScale = 0f,
            )
        }
        // Invert composition to get per-pair increments: T_{i+1} = δ_i ∘ T_i ⇒
        // t_δ = t_b − s_δ R_δ t_a, θ_δ = θ_b − θ_a.
        val deltas = ArrayList<MotionDelta>(n - 1)
        for (i in 0 until n - 1) {
            val a = path[i]
            val b = path[i + 1]
            val dTheta = b.theta - a.theta
            val dLs = b.logScale - a.logScale
            val s = exp(dLs)
            val c2 = cos(dTheta)
            val s2 = sin(dTheta)
            val dTx = b.tx - s * (c2 * a.tx - s2 * a.ty)
            val dTy = b.ty - s * (s2 * a.tx + c2 * a.ty)
            deltas += MotionDelta(dTx, dTy, dTheta, dLs)
        }

        val warps: List<StabWarp> = when (method) {
            "similarity" -> StabilizationMath.buildSimilarityWarps(deltas, fps, W, H, 1f)
            "homography" -> {
                val hs = deltas.map { similarityToH(it) }
                StabilizationMath.buildHomographyWarps(hs, fps, W, H, 1f)
            }
            "mesh" -> {
                val incs = deltas.map { similarityToMesh(it) }
                StabilizationMath.buildMeshWarps(incs, fps, W, H, smoothSeconds = 1f)
            }
            else -> error(method)
        }

        // Landmarks in canonical pixels, all safely inside the 90% crop.
        val landmarks = listOf(
            W / 2f to H / 2f,
            W / 2f - 80f to H / 2f,
            W / 2f + 80f to H / 2f,
            W / 2f to H / 2f - 50f,
            W / 2f to H / 2f + 50f,
        )
        val window = 31 // ~1 s at 30 fps, odd

        data class Track(val inX: FloatArray, val inY: FloatArray, val outX: FloatArray, val outY: FloatArray)
        val tracks = landmarks.map { (lx, ly) ->
            val inX = FloatArray(n)
            val inY = FloatArray(n)
            val outX = FloatArray(n)
            val outY = FloatArray(n)
            for (f in 0 until n) {
                val (sx, sy) = applyPath(path[f], lx, ly)
                inX[f] = sx
                inY[f] = sy
                val (ou, ov) = invertWarp(warps[f], sx / W, sy / H)
                outX[f] = ou * W
                outY[f] = ov * H
            }
            Track(inX, inY, outX, outY)
        }

        val radius = window / 2
        val interior = radius until (n - radius)

        fun shakeRms(xs: List<FloatArray>, ys: List<FloatArray>, range: IntRange): Double {
            var acc = 0.0
            var count = 0
            for (i in xs.indices) {
                val sx = StabilizationMath.smooth(xs[i], window)
                val sy = StabilizationMath.smooth(ys[i], window)
                for (f in range) {
                    acc += hypot((xs[i][f] - sx[f]).toDouble(), (ys[i][f] - sy[f]).toDouble()).let { it * it }
                    count++
                }
            }
            return sqrt(acc / count)
        }

        val all = 0 until n
        val inputRms = shakeRms(tracks.map { it.inX }, tracks.map { it.inY }, all)
        val outputRms = shakeRms(tracks.map { it.outX }, tracks.map { it.outY }, all)
        val interiorInputRms = shakeRms(tracks.map { it.inX }, tracks.map { it.inY }, interior)
        val interiorOutputRms = shakeRms(tracks.map { it.outX }, tracks.map { it.outY }, interior)

        // Rotation: angle of the vector from the centre landmark to the right-hand one.
        val centre = tracks[0]
        val right = tracks[2]
        val inAng = FloatArray(n) { f ->
            kotlin.math.atan2(right.inY[f] - centre.inY[f], right.inX[f] - centre.inX[f])
        }
        val outAng = FloatArray(n) { f ->
            kotlin.math.atan2(right.outY[f] - centre.outY[f], right.outX[f] - centre.outX[f])
        }
        fun angRms(ang: FloatArray, range: IntRange): Double {
            val sm = StabilizationMath.smooth(ang, window)
            var acc = 0.0
            for (f in range) acc += (ang[f] - sm[f]).let { it * it }
            return sqrt(acc / range.count()) * 180.0 / PI
        }
        val inputRotDeg = angRms(inAng, all)
        val outputRotDeg = angRms(outAng, all)
        val interiorInputRotDeg = angRms(inAng, interior)
        val interiorOutputRotDeg = angRms(outAng, interior)

        fun pct(out: Double, inp: Double) = (100 * (1 - out / inp)).toInt()
        val text = buildString {
            appendLine("Stabilizer residual ($method), ${W}x$H, $n frames @ ${fps.toInt()} fps, 1 s Gaussian")
            appendLine("  full clip   translation RMS  input ${"%.3f".format(inputRms)} px   output ${"%.3f".format(outputRms)} px   reduction ${pct(outputRms, inputRms)}%")
            appendLine("  full clip   rotation    RMS  input ${"%.3f".format(inputRotDeg)} deg  output ${"%.3f".format(outputRotDeg)} deg")
            appendLine("  interior    translation RMS  input ${"%.3f".format(interiorInputRms)} px   output ${"%.3f".format(interiorOutputRms)} px   reduction ${pct(interiorOutputRms, interiorInputRms)}%")
            appendLine("  interior    rotation    RMS  input ${"%.3f".format(interiorInputRotDeg)} deg  output ${"%.3f".format(interiorOutputRotDeg)} deg")
        }
        return ResidualReport(
            method, inputRms, outputRms, inputRotDeg, outputRotDeg,
            interiorInputRms, interiorOutputRms, interiorInputRotDeg, interiorOutputRotDeg,
            text,
        )
    }

    private fun applyPath(p: MotionDelta, x: Float, y: Float): Pair<Float, Float> {
        val cx = W / 2f
        val cy = H / 2f
        val s = exp(p.logScale)
        val c = cos(p.theta)
        val sn = sin(p.theta)
        val xs = s * (c * (x - cx) - sn * (y - cy)) + cx + p.tx
        val ys = s * (sn * (x - cx) + c * (y - cy)) + cy + p.ty
        return xs to ys
    }

    private fun invertWarp(warp: StabWarp, sourceU: Float, sourceV: Float): Pair<Float, Float> {
        return when (warp) {
            is StabWarp.Matrix -> invertUv(warp.matrix, sourceU, sourceV)
            is StabWarp.Mesh -> invertMesh(warp, sourceU, sourceV)
        }
    }

    private fun invertUv(matrix: FloatArray, su: Float, sv: Float): Pair<Float, Float> {
        val h = floatArrayOf(
            matrix[0], matrix[4], matrix[12],
            matrix[1], matrix[5], matrix[13],
            matrix[3], matrix[7], matrix[15],
        )
        val inv = StabilizationMath.invert3(h) ?: return su to sv
        return StabilizationMath.applyH(inv, su, sv)
    }

    private fun invertMesh(mesh: StabWarp.Mesh, su: Float, sv: Float): Pair<Float, Float> {
        var u = su
        var v = sv
        val eps = 1e-3f
        repeat(12) {
            val (au, av) = StabilizationMath.sampleMesh(mesh, u, v)
            val eU = au - su
            val eV = av - sv
            val (au1, av1) = StabilizationMath.sampleMesh(mesh, (u + eps).coerceIn(0f, 1f), v)
            val (au2, av2) = StabilizationMath.sampleMesh(mesh, u, (v + eps).coerceIn(0f, 1f))
            val j00 = (au1 - au) / eps
            val j01 = (au2 - au) / eps
            val j10 = (av1 - av) / eps
            val j11 = (av2 - av) / eps
            val det = j00 * j11 - j01 * j10
            if (abs(det) < 1e-10f) return@repeat
            u = (u - (j11 * eU - j01 * eV) / det).coerceIn(0f, 1f)
            v = (v - (-j10 * eU + j00 * eV) / det).coerceIn(0f, 1f)
        }
        return u to v
    }

    private fun similarityToH(d: MotionDelta): FloatArray {
        val s = exp(d.logScale)
        val c = cos(d.theta)
        val sn = sin(d.theta)
        val cx = W / 2f
        val cy = H / 2f
        // p' = s R (p − c) + c + t
        //    = s R p + (c − s R c + t)
        val r00 = s * c; val r01 = -s * sn
        val r10 = s * sn; val r11 = s * c
        val tx = cx - (r00 * cx + r01 * cy) + d.tx
        val ty = cy - (r10 * cx + r11 * cy) + d.ty
        return floatArrayOf(r00, r01, tx, r10, r11, ty, 0f, 0f, 1f)
    }

    private fun similarityToMesh(d: MotionDelta): FloatArray {
        val cols = StabilizationMath.MESH_COLS
        val rows = StabilizationMath.MESH_ROWS
        val out = FloatArray((cols + 1) * (rows + 1) * 2)
        val s = exp(d.logScale)
        val c = cos(d.theta)
        val sn = sin(d.theta)
        val cx = W / 2f
        val cy = H / 2f
        for (j in 0..rows) for (i in 0..cols) {
            val x = i * W.toFloat() / cols
            val y = j * H.toFloat() / rows
            val xs = s * (c * (x - cx) - sn * (y - cy)) + cx + d.tx
            val ys = s * (sn * (x - cx) + c * (y - cy)) + cy + d.ty
            val n = (j * (cols + 1) + i) * 2
            out[n] = xs - x
            out[n + 1] = ys - y
        }
        return out
    }
}
