package io.github.mininxd.interpolate.engine

import android.opengl.GLES11Ext
import android.opengl.GLES20
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Image sources the AI composite can mix: the two source frames at AI resolution, or the network output. */
internal enum class AiLayer { PREV, NEXT, AI }

/**
 * Owns every GL resource used to synthesize frames for one [InterpolationMode]. Must be used on
 * the thread that owns the EGL context.
 *
 * @param srcWidth  decoded frame width (coded, unrotated)
 * @param srcHeight decoded frame height
 * @param outWidth  encoder surface width
 * @param outHeight encoder surface height
 * @param highQuality Block Matching only: bidirectional 1/4 refinement
 * @param aiWidth   network input width for AI modes (0 otherwise)
 * @param aiHeight  network input height for AI modes (0 otherwise)
 * @param stabilize when true, [ingest] first warps the decoder frame by the correction set
 *                  with [setStabWarp] into a same-size buffer, which then feeds the ring
 */
internal class FrameRenderer(
    private val srcWidth: Int,
    private val srcHeight: Int,
    private val outWidth: Int,
    private val outHeight: Int,
    private val mode: InterpolationMode,
    private val highQuality: Boolean = false,
    private val aiWidth: Int = 0,
    private val aiHeight: Int = 0,
    private val stabilize: Boolean = false,
) {
    val oesTexture: Int = GlUtil.oesTexture()

    private val quad: FloatBuffer = GlUtil.floatBuffer(
        floatArrayOf(
            // x, y, u, v
            -1f, -1f, 0f, 0f,
            1f, -1f, 1f, 0f,
            -1f, 1f, 0f, 1f,
            1f, 1f, 1f, 1f,
        ),
    )

    private val isAi = mode.family == ModeFamily.AI
    private val usesCoarseMotion = mode == InterpolationMode.BLOCK_MATCHING ||
        mode == InterpolationMode.MOTION_ADAPTIVE ||
        mode == InterpolationMode.BLOCK_MATCHING_OBMC ||
        mode == InterpolationMode.MC_MEDIAN || isAi
    private val usesAdaptive = mode == InterpolationMode.MOTION_ADAPTIVE
    private val usesObmc = mode == InterpolationMode.BLOCK_MATCHING_OBMC
    private val usesMedian = mode == InterpolationMode.MC_MEDIAN
    private val usesHq = mode == InterpolationMode.BLOCK_MATCHING && highQuality
    private val usesSplat = mode == InterpolationMode.SPLATTING
    private val usesFlow = mode == InterpolationMode.OPTICAL_FLOW || usesSplat
    private val usesPhase = mode == InterpolationMode.PHASE_BASED

    private val programs = ArrayList<Int>()
    private fun prog(fragment: String) = GlUtil.program(Shaders.VERTEX, fragment).also { programs += it }

    private val copyProgram = prog(Shaders.COPY_OES)
    private val plainCopyProgram = if (stabilize) prog(Shaders.COPY_PLAIN) else 0
    private val stabHomogProgram = if (stabilize) GlUtil.program(Shaders.VERTEX_HOMOG, Shaders.COPY_OES_HOMOG).also { programs += it } else 0
    private val stabMeshProgram = if (stabilize) GlUtil.program(Shaders.VERTEX_PASS, Shaders.COPY_OES_MESH).also { programs += it } else 0
    private val compositeProgram = prog(Shaders.COMPOSITE)
    private val adaptiveProgram = if (usesAdaptive) prog(Shaders.COMPOSITE_ADAPTIVE) else 0
    private val obmcProgram = if (usesObmc) prog(Shaders.COMPOSITE_OBMC) else 0
    private val medianProgram = if (usesMedian) prog(Shaders.COMPOSITE_MEDIAN) else 0
    private val lumaProgram = if (usesCoarseMotion) prog(Shaders.LUMA_DOWN) else 0
    private val searchProgram = if (usesCoarseMotion) prog(Shaders.MOTION_SEARCH) else 0
    private val smoothProgram = if (usesCoarseMotion || usesHq) prog(Shaders.MOTION_SMOOTH) else 0
    private val luma4Program = if (usesHq || usesFlow) prog(Shaders.LUMA_DOWN4) else 0
    private val refineProgram = if (usesHq) prog(Shaders.MOTION_REFINE) else 0
    private val hqProgram = if (usesHq) prog(Shaders.COMPOSITE_HQ) else 0
    private val boxProgram = if (usesFlow || isAi) prog(Shaders.COPY_2D) else 0
    private val lkProgram = if (usesFlow) prog(Shaders.FLOW_LK) else 0
    private val flowCompositeProgram = if (usesFlow) prog(Shaders.COMPOSITE_FLOW) else 0
    private val aiProgram = if (isAi) prog(Shaders.COMPOSITE_AI) else 0
    private val importanceProgram = if (usesSplat) prog(Shaders.IMPORTANCE) else 0
    private val splatProgram = if (usesSplat) prog(Shaders.SPLAT) else 0
    private val lumaBoxProgram = if (usesPhase) prog(Shaders.LUMA_BOX) else 0
    private val boxPhaseProgram = if (usesPhase && boxProgram == 0) prog(Shaders.COPY_2D) else boxProgram
    private val rieszProgram = if (usesPhase) prog(Shaders.RIESZ) else 0
    private val phaseBandProgram = if (usesPhase) prog(Shaders.PHASE_BAND) else 0
    private val phaseCompositeProgram = if (usesPhase) prog(Shaders.PHASE_COMPOSITE) else 0

    private val lowWidth = maxOf(8, srcWidth / Shaders.MOTION_SCALE)
    private val lowHeight = maxOf(8, srcHeight / Shaders.MOTION_SCALE)
    private val quarterWidth = maxOf(16, srcWidth / 4)
    private val quarterHeight = maxOf(16, srcHeight / 4)

    private val targets = ArrayList<RenderTarget>()
    private fun target(w: Int, h: Int, filter: Int = GLES20.GL_LINEAR) = RenderTarget(w, h, filter).also { targets += it }
    private fun pairOf(w: Int, h: Int, filter: Int = GLES20.GL_LINEAR) = arrayOf(target(w, h, filter), target(w, h, filter))

    /** Ring of two full-res frames; [prev] and [next] index into it. */
    private val frames = pairOf(srcWidth, srcHeight)

    // Stabilization: the decoder frame is warped into this same-size buffer before ingest.
    private val stabBuffer = if (stabilize) target(srcWidth, srcHeight) else null
    private var stabWarp: StabWarp? = null
    private val meshTexture: Int = if (stabilize) createTexture(StabilizationMath.MESH_COLS + 1, StabilizationMath.MESH_ROWS + 1) else 0
    private val meshPixels: ByteBuffer? = if (stabilize) {
        val n = (StabilizationMath.MESH_COLS + 1) * (StabilizationMath.MESH_ROWS + 1)
        ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder())
    } else {
        null
    }

    /** Sets the warp applied to the next ingested frame. */
    fun setStabWarp(warp: StabWarp) {
        stabWarp = warp
    }

    // Coarse block matching (Motion, Motion HQ, AI detail transfer).
    private val lumas = if (usesCoarseMotion) pairOf(lowWidth, lowHeight) else emptyArray()
    private val mvRaw = if (usesCoarseMotion) target(lowWidth, lowHeight) else null
    private val mvSmooth = if (usesCoarseMotion) target(lowWidth, lowHeight) else null

    // Motion HQ: backward coarse field plus 1/4 refinement in both directions.
    private val mvRawBack = if (usesHq) target(lowWidth, lowHeight) else null
    private val mvSmoothBack = if (usesHq) target(lowWidth, lowHeight) else null
    private val lumas4 = if (usesHq || usesFlow) pairOf(quarterWidth, quarterHeight) else emptyArray()
    private val refRaw = if (usesHq) target(quarterWidth, quarterHeight) else null
    private val refFwd = if (usesHq) target(quarterWidth, quarterHeight) else null
    private val refBwd = if (usesHq) target(quarterWidth, quarterHeight) else null

    // Optical flow pyramid: level 0 is luma/4, each further level halves the size.
    private val flowLevels = if (usesFlow) {
        generateSequence(quarterWidth to quarterHeight) { (w, h) -> (w / 2) to (h / 2) }
            .takeWhile { (w, h) -> w >= 16 && h >= 16 }
            .take(FLOW_LEVELS)
            .toList()
    } else {
        emptyList()
    }
    private val pyramids: Array<List<RenderTarget>> = if (usesFlow) {
        Array(2) { slot -> flowLevels.mapIndexed { i, (w, h) -> if (i == 0) lumas4[slot] else target(w, h) } }
    } else {
        emptyArray()
    }
    private val flowPing = flowLevels.map { (w, h) -> target(w, h, GLES20.GL_NEAREST) }
    private val flowPong = flowLevels.map { (w, h) -> target(w, h, GLES20.GL_NEAREST) }
    private var flowResult: RenderTarget? = null

    // Splatting: forward flow (at prev pixels) in its own ping-pong set, plus importance maps.
    private val flowPingF = if (usesSplat) flowLevels.map { (w, h) -> target(w, h, GLES20.GL_NEAREST) } else emptyList()
    private val flowPongF = if (usesSplat) flowLevels.map { (w, h) -> target(w, h, GLES20.GL_NEAREST) } else emptyList()
    private var flowForward: RenderTarget? = null
    private val importanceF = if (usesSplat) target(quarterWidth, quarterHeight, GLES20.GL_NEAREST) else null
    private val importanceB = if (usesSplat) target(quarterWidth, quarterHeight, GLES20.GL_NEAREST) else null

    // Phase-based: Gaussian luma pyramid (1/2 .. 1/32) and Riesz bands (1/2 .. 1/16) per frame slot.
    private val phaseSizes = if (usesPhase) {
        generateSequence(maxOf(8, srcWidth / 2) to maxOf(8, srcHeight / 2)) { (w, h) -> maxOf(4, w / 2) to maxOf(4, h / 2) }
            .take(PHASE_LEVELS + 1)
            .toList()
    } else {
        emptyList()
    }
    private val gauss: Array<List<RenderTarget>> = if (usesPhase) Array(2) { phaseSizes.map { (w, h) -> target(w, h) } } else emptyArray()
    private val riesz: Array<List<RenderTarget>> =
        if (usesPhase) Array(2) { phaseSizes.take(PHASE_LEVELS).map { (w, h) -> target(w, h) } } else emptyArray()
    private val phaseRec = phaseSizes.take(PHASE_LEVELS).map { (w, h) -> target(w, h) }

    // AI: source frames at network resolution, network output texture, readback buffer.
    private val aiSmall = if (isAi) pairOf(aiWidth, aiHeight) else emptyArray()
    private val aiTexture: Int = if (isAi) createTexture(aiWidth, aiHeight) else 0
    private val pixelBuffer: ByteBuffer? = if (isAi) {
        ByteBuffer.allocateDirect(aiWidth * aiHeight * 4).order(ByteOrder.nativeOrder())
    } else {
        null
    }

    private var prev = 0
    private var next = 1
    private var pairValid = false

    init {
        // Neutral vector fields (0.5, 0.5 == zero motion) so every output is defined.
        listOfNotNull(mvSmooth, mvSmoothBack, refFwd, refBwd).forEach {
            it.bind()
            GLES20.glClearColor(0.5f, 0.5f, 0f, 1f)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 1)
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
        GlUtil.check("FrameRenderer init")
    }

    /** Copies the freshly latched SurfaceTexture image into the "next" slot and builds its per-frame data. */
    fun ingest(texMatrix: FloatArray) {
        val stab = stabBuffer
        if (stab != null) {
            // Stored-frame colour at s is OES(texMatrix · s). The warp W maps output p to
            // stored-frame s = W(p), so the OES coordinate is texMatrix · W(p).
            // That is texMatrix * W, NOT W * texMatrix: a Y-flip in texMatrix would otherwise
            // reverse the sign of a vertical correction.
            stab.bind()
            when (val warp = stabWarp) {
                is StabWarp.Mesh -> {
                    uploadMesh(warp)
                    GLES20.glUseProgram(stabMeshProgram)
                    bindTexture(stabMeshProgram, "uTex", 0, oesTexture, external = true)
                    GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, meshTexture)
                    GLES20.glUniform1i(loc(stabMeshProgram, "uMesh"), 1)
                    draw(stabMeshProgram, texMatrix)
                }
                is StabWarp.Matrix, null -> {
                    val combined = FloatArray(16)
                    android.opengl.Matrix.multiplyMM(combined, 0, texMatrix, 0, (warp as? StabWarp.Matrix)?.matrix ?: GlUtil.IDENTITY, 0)
                    GLES20.glUseProgram(stabHomogProgram)
                    bindTexture(stabHomogProgram, "uTex", 0, oesTexture, external = true)
                    draw(stabHomogProgram, combined)
                }
            }
            frames[next].bind()
            GLES20.glUseProgram(plainCopyProgram)
            bindTexture(plainCopyProgram, "uTex", 0, stab.texture)
            draw(plainCopyProgram)
        } else {
            frames[next].bind()
            GLES20.glUseProgram(copyProgram)
            bindTexture(copyProgram, "uTex", 0, oesTexture, external = true)
            draw(copyProgram, texMatrix)
        }
        if (usesCoarseMotion) {
            lumas[next].bind()
            GLES20.glUseProgram(lumaProgram)
            bindTexture(lumaProgram, "uTex", 0, frames[next].texture)
            GLES20.glUniform2f(loc(lumaProgram, "uSrcTexel"), 1f / srcWidth, 1f / srcHeight)
            draw(lumaProgram)
        }
        if (usesHq || usesFlow) {
            lumas4[next].bind()
            GLES20.glUseProgram(luma4Program)
            bindTexture(luma4Program, "uTex", 0, frames[next].texture)
            GLES20.glUniform2f(loc(luma4Program, "uSrcTexel"), 1f / srcWidth, 1f / srcHeight)
            draw(luma4Program)
        }
        if (usesFlow) {
            val levels = pyramids[next]
            for (i in 1 until levels.size) {
                box(levels[i - 1], levels[i], spread = 0.5f)
            }
        }
        if (usesPhase) {
            val g = gauss[next]
            g[0].bind()
            GLES20.glUseProgram(lumaBoxProgram)
            bindTexture(lumaBoxProgram, "uTex", 0, frames[next].texture)
            GLES20.glUniform2f(loc(lumaBoxProgram, "uSrcTexel"), 1f / srcWidth, 1f / srcHeight)
            GLES20.glUniform1f(loc(lumaBoxProgram, "uSpread"), 0.5f)
            draw(lumaBoxProgram)
            for (i in 1 until g.size) box(g[i - 1], g[i], spread = 0.5f, program = boxPhaseProgram)
            for (i in 0 until PHASE_LEVELS) {
                val out = riesz[next][i]
                out.bind()
                GLES20.glUseProgram(rieszProgram)
                bindTexture(rieszProgram, "uFine", 0, g[i].texture)
                bindTexture(rieszProgram, "uCoarse", 1, g[i + 1].texture)
                GLES20.glUniform2f(loc(rieszProgram, "uTexel"), 1f / out.width, 1f / out.height)
                draw(rieszProgram)
            }
        }
        if (isAi) {
            val spread = 0.25f * maxOf(srcWidth.toFloat() / aiWidth, srcHeight.toFloat() / aiHeight).coerceAtLeast(1f)
            box(frames[next], aiSmall[next], spread)
        }
        pairValid = false
        GlUtil.check("ingest")
    }

    /** The "next" frame becomes "prev" for the following pair. */
    fun advance() {
        val t = prev; prev = next; next = t
        pairValid = false
    }

    private fun box(src: RenderTarget, dst: RenderTarget, spread: Float, program: Int = boxProgram) {
        dst.bind()
        GLES20.glUseProgram(program)
        bindTexture(program, "uTex", 0, src.texture)
        GLES20.glUniform2f(loc(program, "uSrcTexel"), 1f / src.width, 1f / src.height)
        GLES20.glUniform1f(loc(program, "uSpread"), spread)
        draw(program)
    }

    private fun preparePair() {
        if (pairValid) return
        if (usesCoarseMotion) {
            search(lumas[prev], lumas[next], mvRaw!!, mvSmooth!!)
        }
        if (usesHq) {
            // Backward: prev(x) ≈ next(x + e), found by swapping the roles of the two frames.
            search(lumas[next], lumas[prev], mvRawBack!!, mvSmoothBack!!)
            refine(lumas4[prev], lumas4[next], mvSmooth!!, refFwd!!)
            refine(lumas4[next], lumas4[prev], mvSmoothBack, refBwd!!)
        }
        if (usesFlow) {
            // d with next(x) ≈ prev(x + d): defined at next-frame pixels.
            flowResult = estimateFlow(prev, next, flowPing, flowPong)
        }
        if (usesSplat) {
            // F with prev(x) ≈ next(x + F): defined at prev-frame pixels.
            flowForward = estimateFlow(next, prev, flowPingF, flowPongF)
            importance(lumas4[prev], lumas4[next], flowForward!!, importanceF!!)
            importance(lumas4[next], lumas4[prev], flowResult!!, importanceB!!)
        }
        pairValid = true
        GlUtil.check("preparePair")
    }

    private fun search(prevLuma: RenderTarget, nextLuma: RenderTarget, raw: RenderTarget, smooth: RenderTarget) {
        raw.bind()
        GLES20.glUseProgram(searchProgram)
        bindTexture(searchProgram, "uPrev", 0, prevLuma.texture)
        bindTexture(searchProgram, "uNext", 1, nextLuma.texture)
        GLES20.glUniform2f(loc(searchProgram, "uTexel"), 1f / lowWidth, 1f / lowHeight)
        draw(searchProgram)
        smooth(raw, smooth)
    }

    private fun smooth(raw: RenderTarget, out: RenderTarget) {
        out.bind()
        GLES20.glUseProgram(smoothProgram)
        bindTexture(smoothProgram, "uMv", 0, raw.texture)
        GLES20.glUniform2f(loc(smoothProgram, "uTexel"), 1f / raw.width, 1f / raw.height)
        draw(smoothProgram)
    }

    private fun refine(prevLuma: RenderTarget, nextLuma: RenderTarget, coarse: RenderTarget, out: RenderTarget) {
        val raw = refRaw!!
        raw.bind()
        GLES20.glUseProgram(refineProgram)
        bindTexture(refineProgram, "uPrev", 0, prevLuma.texture)
        bindTexture(refineProgram, "uNext", 1, nextLuma.texture)
        bindTexture(refineProgram, "uCoarse", 2, coarse.texture)
        GLES20.glUniform2f(loc(refineProgram, "uTexel"), 1f / quarterWidth, 1f / quarterHeight)
        GLES20.glUniform2f(loc(refineProgram, "uCoarseTexel"), 1f / lowWidth, 1f / lowHeight)
        draw(refineProgram)
        smooth(raw, out)
    }

    private fun importance(src: RenderTarget, dst: RenderTarget, flow: RenderTarget, out: RenderTarget) {
        out.bind()
        GLES20.glUseProgram(importanceProgram)
        bindTexture(importanceProgram, "uSrc", 0, src.texture)
        bindTexture(importanceProgram, "uDst", 1, dst.texture)
        bindTexture(importanceProgram, "uFlow", 2, flow.texture)
        GLES20.glUniform2f(loc(importanceProgram, "uFull"), srcWidth.toFloat(), srcHeight.toFloat())
        draw(importanceProgram)
    }

    /**
     * Coarse-to-fine Lucas-Kanade, [FLOW_ITERATIONS] iterations per level. Finds d with
     * frame[b](x) ≈ frame[a](x + d).
     */
    private fun estimateFlow(a: Int, b: Int, ping: List<RenderTarget>, pong: List<RenderTarget>): RenderTarget? {
        var current: RenderTarget? = null
        for (level in flowLevels.indices.reversed()) {
            val prevLuma = pyramids[a][level]
            val nextLuma = pyramids[b][level]
            repeat(FLOW_ITERATIONS) { iter ->
                val out = if ((level + iter) % 2 == 0) ping[level] else pong[level]
                out.bind()
                GLES20.glUseProgram(lkProgram)
                bindTexture(lkProgram, "uPrev", 0, prevLuma.texture)
                bindTexture(lkProgram, "uNext", 1, nextLuma.texture)
                val init = current
                bindTexture(lkProgram, "uFlow", 2, init?.texture ?: prevLuma.texture)
                GLES20.glUniform2f(loc(lkProgram, "uFlowSize"), (init?.width ?: 1).toFloat(), (init?.height ?: 1).toFloat())
                GLES20.glUniform2f(loc(lkProgram, "uTexel"), 1f / prevLuma.width, 1f / prevLuma.height)
                GLES20.glUniform2f(loc(lkProgram, "uFull"), srcWidth.toFloat(), srcHeight.toFloat())
                GLES20.glUniform1f(loc(lkProgram, "uHasFlow"), if (init != null) 1f else 0f)
                draw(lkProgram)
                current = out
            }
        }
        return current
    }

    private fun renderPhase(phase: Float) {
        for (level in PHASE_LEVELS - 1 downTo 0) {
            val out = phaseRec[level]
            out.bind()
            GLES20.glUseProgram(phaseBandProgram)
            bindTexture(phaseBandProgram, "uRp", 0, riesz[prev][level].texture)
            bindTexture(phaseBandProgram, "uRn", 1, riesz[next][level].texture)
            val top = level == PHASE_LEVELS - 1
            bindTexture(phaseBandProgram, "uBase", 2, if (top) gauss[prev][PHASE_LEVELS].texture else phaseRec[level + 1].texture)
            bindTexture(phaseBandProgram, "uBaseN", 3, gauss[next][PHASE_LEVELS].texture)
            GLES20.glUniform1f(loc(phaseBandProgram, "uBaseIsGauss"), if (top) 1f else 0f)
            GLES20.glUniform1f(loc(phaseBandProgram, "uT"), phase)
            draw(phaseBandProgram)
        }
        bindOutput()
        GLES20.glUseProgram(phaseCompositeProgram)
        bindTexture(phaseCompositeProgram, "uPrev", 0, frames[prev].texture)
        bindTexture(phaseCompositeProgram, "uNext", 1, frames[next].texture)
        bindTexture(phaseCompositeProgram, "uRec", 2, phaseRec[0].texture)
        bindTexture(phaseCompositeProgram, "uGp", 3, gauss[prev][0].texture)
        bindTexture(phaseCompositeProgram, "uGn", 4, gauss[next][0].texture)
        GLES20.glUniform1f(loc(phaseCompositeProgram, "uT"), phase)
        draw(phaseCompositeProgram)
    }

    /**
     * Renders the frame at phase [t] (0 = prev, 1 = next) into the encoder surface for the
     * classic modes. When [usePrevOnly] is set the previous frame is emitted as-is (stream tail).
     */
    fun renderOutput(t: Float, usePrevOnly: Boolean = false) {
        var phase = if (usePrevOnly) 0f else t.coerceIn(0f, 1f)
        if (mode == InterpolationMode.DUPLICATE || isAi) phase = if (phase < 0.5f) 0f else 1f
        val synthesize = !usePrevOnly && phase > 0.001f && phase < 0.999f
        if (synthesize && mode != InterpolationMode.BLEND && !usesPhase) preparePair()

        if (synthesize && usesPhase) {
            renderPhase(phase)
            GlUtil.check("renderOutput")
            return
        }
        bindOutput()
        when {
            synthesize && usesSplat && flowResult != null && flowForward != null -> {
                GLES20.glUseProgram(splatProgram)
                bindTexture(splatProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(splatProgram, "uNext", 1, frames[next].texture)
                bindTexture(splatProgram, "uFlowF", 2, flowForward!!.texture)
                bindTexture(splatProgram, "uFlowB", 3, flowResult!!.texture)
                bindTexture(splatProgram, "uZF", 4, importanceF!!.texture)
                bindTexture(splatProgram, "uZB", 5, importanceB!!.texture)
                GLES20.glUniform2f(loc(splatProgram, "uFlowSize"), quarterWidth.toFloat(), quarterHeight.toFloat())
                GLES20.glUniform2f(loc(splatProgram, "uFull"), srcWidth.toFloat(), srcHeight.toFloat())
                GLES20.glUniform1f(loc(splatProgram, "uT"), phase)
                draw(splatProgram)
            }
            synthesize && usesAdaptive -> {
                GLES20.glUseProgram(adaptiveProgram)
                bindTexture(adaptiveProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(adaptiveProgram, "uNext", 1, frames[next].texture)
                bindTexture(adaptiveProgram, "uMv", 2, mvSmooth!!.texture)
                GLES20.glUniform2f(
                    loc(adaptiveProgram, "uRange"),
                    Shaders.SEARCH_RADIUS.toFloat() / lowWidth,
                    Shaders.SEARCH_RADIUS.toFloat() / lowHeight,
                )
                GLES20.glUniform2f(loc(adaptiveProgram, "uTexel"), 1f / srcWidth, 1f / srcHeight)
                GLES20.glUniform1f(loc(adaptiveProgram, "uT"), phase)
                draw(adaptiveProgram)
            }
            synthesize && usesObmc -> {
                GLES20.glUseProgram(obmcProgram)
                bindTexture(obmcProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(obmcProgram, "uNext", 1, frames[next].texture)
                bindTexture(obmcProgram, "uMv", 2, mvSmooth!!.texture)
                GLES20.glUniform2f(
                    loc(obmcProgram, "uRange"),
                    Shaders.SEARCH_RADIUS.toFloat() / lowWidth,
                    Shaders.SEARCH_RADIUS.toFloat() / lowHeight,
                )
                GLES20.glUniform2f(loc(obmcProgram, "uLowSize"), lowWidth.toFloat(), lowHeight.toFloat())
                GLES20.glUniform1f(loc(obmcProgram, "uT"), phase)
                draw(obmcProgram)
            }
            synthesize && usesMedian -> {
                GLES20.glUseProgram(medianProgram)
                bindTexture(medianProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(medianProgram, "uNext", 1, frames[next].texture)
                bindTexture(medianProgram, "uMv", 2, mvSmooth!!.texture)
                GLES20.glUniform2f(
                    loc(medianProgram, "uRange"),
                    Shaders.SEARCH_RADIUS.toFloat() / lowWidth,
                    Shaders.SEARCH_RADIUS.toFloat() / lowHeight,
                )
                GLES20.glUniform1f(loc(medianProgram, "uT"), phase)
                draw(medianProgram)
            }
            synthesize && usesHq -> {
                GLES20.glUseProgram(hqProgram)
                bindTexture(hqProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(hqProgram, "uNext", 1, frames[next].texture)
                bindTexture(hqProgram, "uFwd", 2, refFwd!!.texture)
                bindTexture(hqProgram, "uBwd", 3, refBwd!!.texture)
                GLES20.glUniform2f(
                    loc(hqProgram, "uRange"),
                    Shaders.HQ_RANGE.toFloat() / quarterWidth,
                    Shaders.HQ_RANGE.toFloat() / quarterHeight,
                )
                GLES20.glUniform1f(loc(hqProgram, "uT"), phase)
                draw(hqProgram)
            }
            synthesize && mode == InterpolationMode.OPTICAL_FLOW && flowResult != null -> {
                val flow = flowResult!!
                GLES20.glUseProgram(flowCompositeProgram)
                bindTexture(flowCompositeProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(flowCompositeProgram, "uNext", 1, frames[next].texture)
                bindTexture(flowCompositeProgram, "uFlow", 2, flow.texture)
                GLES20.glUniform2f(loc(flowCompositeProgram, "uFlowSize"), flow.width.toFloat(), flow.height.toFloat())
                GLES20.glUniform2f(loc(flowCompositeProgram, "uFull"), srcWidth.toFloat(), srcHeight.toFloat())
                GLES20.glUniform1f(loc(flowCompositeProgram, "uT"), phase)
                draw(flowCompositeProgram)
            }
            else -> {
                val useMotion = synthesize && mode == InterpolationMode.BLOCK_MATCHING
                GLES20.glUseProgram(compositeProgram)
                bindTexture(compositeProgram, "uPrev", 0, frames[prev].texture)
                bindTexture(compositeProgram, "uNext", 1, frames[if (usePrevOnly) prev else next].texture)
                bindTexture(compositeProgram, "uMv", 2, mvSmooth?.texture ?: frames[prev].texture)
                GLES20.glUniform2f(
                    loc(compositeProgram, "uRange"),
                    Shaders.SEARCH_RADIUS.toFloat() / lowWidth,
                    Shaders.SEARCH_RADIUS.toFloat() / lowHeight,
                )
                GLES20.glUniform1f(loc(compositeProgram, "uT"), phase)
                GLES20.glUniform1f(loc(compositeProgram, "uMotion"), if (useMotion) 1f else 0f)
                draw(compositeProgram)
            }
        }
        GlUtil.check("renderOutput")
    }

    /**
     * Reads the most recently ingested frame at network resolution as float32 NHWC RGB in 0..1,
     * rows top to bottom.
     */
    fun readAiInput(): FloatArray {
        val buf = pixelBuffer!!
        val src = aiSmall[next]
        src.bind()
        buf.clear()
        GLES20.glReadPixels(0, 0, aiWidth, aiHeight, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
        GlUtil.check("readAiInput")
        val out = FloatArray(aiWidth * aiHeight * 3)
        val inv = 1f / 255f
        for (y in 0 until aiHeight) {
            var s = (aiHeight - 1 - y) * aiWidth * 4 // GL rows are bottom-up
            var d = y * aiWidth * 3
            repeat(aiWidth) {
                out[d] = (buf.get(s).toInt() and 0xFF) * inv
                out[d + 1] = (buf.get(s + 1).toInt() and 0xFF) * inv
                out[d + 2] = (buf.get(s + 2).toInt() and 0xFF) * inv
                s += 4
                d += 3
            }
        }
        return out
    }

    /** Uploads a network output (same layout as [readAiInput]) to the AI texture. */
    fun uploadAi(data: FloatArray) {
        val buf = pixelBuffer!!
        buf.clear()
        for (y in 0 until aiHeight) {
            var s = (aiHeight - 1 - y) * aiWidth * 3
            var d = y * aiWidth * 4
            repeat(aiWidth) {
                buf.put(d, toByte(data[s]))
                buf.put(d + 1, toByte(data[s + 1]))
                buf.put(d + 2, toByte(data[s + 2]))
                buf.put(d + 3, -1)
                s += 3
                d += 4
            }
        }
        buf.position(0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, aiTexture)
        GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, aiWidth, aiHeight, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
        GlUtil.check("uploadAi")
    }

    /**
     * AI composite at phase [t]: mixes layers [a] and [b] by [w] at network resolution and adds
     * full-resolution detail from the block-matching warp at the same phase.
     */
    fun renderAi(t: Float, a: AiLayer, b: AiLayer, w: Float) {
        preparePair()
        bindOutput()
        GLES20.glUseProgram(aiProgram)
        bindTexture(aiProgram, "uPrev", 0, frames[prev].texture)
        bindTexture(aiProgram, "uNext", 1, frames[next].texture)
        bindTexture(aiProgram, "uMv", 2, mvSmooth!!.texture)
        bindTexture(aiProgram, "uA", 3, layerTexture(a))
        bindTexture(aiProgram, "uB", 4, layerTexture(b))
        GLES20.glUniform2f(
            loc(aiProgram, "uRange"),
            Shaders.SEARCH_RADIUS.toFloat() / lowWidth,
            Shaders.SEARCH_RADIUS.toFloat() / lowHeight,
        )
        GLES20.glUniform2f(loc(aiProgram, "uAiTexel"), 1f / aiWidth, 1f / aiHeight)
        GLES20.glUniform1f(loc(aiProgram, "uT"), t.coerceIn(0f, 1f))
        GLES20.glUniform1f(loc(aiProgram, "uW"), w.coerceIn(0f, 1f))
        draw(aiProgram)
        GlUtil.check("renderAi")
    }

    private fun layerTexture(layer: AiLayer): Int = when (layer) {
        AiLayer.PREV -> aiSmall[prev].texture
        AiLayer.NEXT -> aiSmall[next].texture
        AiLayer.AI -> aiTexture
    }

    /** Framebuffer the final pass draws into: 0 is the encoder surface; the upscaler supplies its own. */
    var outputFbo = 0

    private fun bindOutput() {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, outputFbo)
        GLES20.glViewport(0, 0, outWidth, outHeight)
    }

    private fun toByte(v: Float): Byte {
        val i = (v * 255f + 0.5f).toInt()
        return (if (i < 0) 0 else if (i > 255) 255 else i).toByte()
    }

    private fun createTexture(w: Int, h: Int): Int {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t[0])
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GlUtil.check("createTexture")
        return t[0]
    }

    private val locations = HashMap<Long, Int>()

    private fun loc(program: Int, name: String): Int {
        val key = (program.toLong() shl 32) xor name.hashCode().toLong()
        return locations.getOrPut(key) { GLES20.glGetUniformLocation(program, name) }
    }

    private fun bindTexture(program: Int, name: String, unit: Int, texture: Int, external: Boolean = false) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(if (external) GLES11Ext.GL_TEXTURE_EXTERNAL_OES else GLES20.GL_TEXTURE_2D, texture)
        GLES20.glUniform1i(loc(program, name), unit)
    }

    /** Packs source UVs as `uv * 0.5 + 0.25` into an RG8 texture so the shader can bilinear-filter them. */
    private fun uploadMesh(mesh: StabWarp.Mesh) {
        val buf = meshPixels!!
        buf.clear()
        val expected = (mesh.cols + 1) * (mesh.rows + 1)
        check(mesh.uv.size >= expected * 2) { "mesh uv short" }
        for (i in 0 until expected) {
            val u = (mesh.uv[i * 2] * 0.5f + 0.25f).coerceIn(0f, 1f)
            val v = (mesh.uv[i * 2 + 1] * 0.5f + 0.25f).coerceIn(0f, 1f)
            buf.put((u * 255f + 0.5f).toInt().toByte())
            buf.put((v * 255f + 0.5f).toInt().toByte())
            buf.put(0)
            buf.put(-1)
        }
        buf.position(0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, meshTexture)
        GLES20.glTexSubImage2D(
            GLES20.GL_TEXTURE_2D, 0, 0, 0, mesh.cols + 1, mesh.rows + 1,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf,
        )
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
    }

    private fun draw(program: Int, texMatrix: FloatArray = GlUtil.IDENTITY) {
        GLES20.glUniformMatrix4fv(loc(program, "uTexMatrix"), 1, false, texMatrix, 0)
        quad.position(0)
        GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(0)
        quad.position(2)
        GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(1)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    fun release() {
        targets.forEach { it.release() }
        programs.forEach { GLES20.glDeleteProgram(it) }
        if (aiTexture != 0) GLES20.glDeleteTextures(1, intArrayOf(aiTexture), 0)
        if (meshTexture != 0) GLES20.glDeleteTextures(1, intArrayOf(meshTexture), 0)
        GLES20.glDeleteTextures(1, intArrayOf(oesTexture), 0)
    }

    private companion object {
        const val FLOW_LEVELS = 4
        const val FLOW_ITERATIONS = 3
        const val PHASE_LEVELS = 4
    }
}
