package io.github.mininxd.interpolate.engine

import android.opengl.GLES11Ext
import android.opengl.GLES20
import java.nio.FloatBuffer

/**
 * Owns every GL resource used to synthesize frames. Must be used on the thread that owns the EGL
 * context.
 *
 * @param srcWidth  decoded frame width (coded, unrotated)
 * @param srcHeight decoded frame height
 * @param outWidth  encoder surface width
 * @param outHeight encoder surface height
 */
internal class FrameRenderer(
    private val srcWidth: Int,
    private val srcHeight: Int,
    private val outWidth: Int,
    private val outHeight: Int,
    private val motion: Boolean,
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

    private val copyProgram = GlUtil.program(Shaders.VERTEX, Shaders.COPY_OES)
    private val compositeProgram = GlUtil.program(Shaders.VERTEX, Shaders.COMPOSITE)
    private val lumaProgram = if (motion) GlUtil.program(Shaders.VERTEX, Shaders.LUMA_DOWN) else 0
    private val searchProgram = if (motion) GlUtil.program(Shaders.VERTEX, Shaders.MOTION_SEARCH) else 0
    private val smoothProgram = if (motion) GlUtil.program(Shaders.VERTEX, Shaders.MOTION_SMOOTH) else 0

    private val lowWidth = maxOf(8, srcWidth / Shaders.MOTION_SCALE)
    private val lowHeight = maxOf(8, srcHeight / Shaders.MOTION_SCALE)

    /** Ring of two full-res frames; [prev] and [next] index into it. */
    private val frames = arrayOf(RenderTarget(srcWidth, srcHeight), RenderTarget(srcWidth, srcHeight))
    private val lumas = if (motion) arrayOf(RenderTarget(lowWidth, lowHeight), RenderTarget(lowWidth, lowHeight)) else emptyArray()
    private val mvRaw = if (motion) RenderTarget(lowWidth, lowHeight) else null
    private val mvSmooth = if (motion) RenderTarget(lowWidth, lowHeight) else null
    private var prev = 0
    private var next = 1
    private var motionValid = false

    init {
        // Neutral vector field (0.5, 0.5 == zero motion) so blend-only output is always defined.
        mvSmooth?.let {
            it.bind()
            GLES20.glClearColor(0.5f, 0.5f, 0f, 1f)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDisable(GLES20.GL_BLEND)
        GlUtil.check("FrameRenderer init")
    }

    /** Copies the freshly latched SurfaceTexture image into the "next" slot. */
    fun ingest(texMatrix: FloatArray) {
        frames[next].bind()
        GLES20.glUseProgram(copyProgram)
        bindTexture(copyProgram, "uTex", 0, oesTexture, external = true)
        draw(copyProgram, texMatrix)
        if (motion) {
            lumas[next].bind()
            GLES20.glUseProgram(lumaProgram)
            bindTexture(lumaProgram, "uTex", 0, frames[next].texture)
            GLES20.glUniform2f(loc(lumaProgram, "uSrcTexel"), 1f / srcWidth, 1f / srcHeight)
            draw(lumaProgram)
        }
        motionValid = false
        GlUtil.check("ingest")
    }

    /** The "next" frame becomes "prev" for the following pair. */
    fun advance() {
        val t = prev; prev = next; next = t
        motionValid = false
    }

    private fun estimateMotion() {
        val raw = mvRaw ?: return
        val smooth = mvSmooth ?: return
        raw.bind()
        GLES20.glUseProgram(searchProgram)
        bindTexture(searchProgram, "uPrev", 0, lumas[prev].texture)
        bindTexture(searchProgram, "uNext", 1, lumas[next].texture)
        GLES20.glUniform2f(loc(searchProgram, "uTexel"), 1f / lowWidth, 1f / lowHeight)
        draw(searchProgram)

        smooth.bind()
        GLES20.glUseProgram(smoothProgram)
        bindTexture(smoothProgram, "uMv", 0, raw.texture)
        GLES20.glUniform2f(loc(smoothProgram, "uTexel"), 1f / lowWidth, 1f / lowHeight)
        draw(smoothProgram)
        motionValid = true
        GlUtil.check("estimateMotion")
    }

    /**
     * Renders the frame at phase [t] (0 = prev, 1 = next) into the encoder surface.
     * When [usePrevOnly] is set the previous frame is emitted as-is (stream tail).
     */
    fun renderOutput(t: Float, usePrevOnly: Boolean = false) {
        val phase = if (usePrevOnly) 0f else t.coerceIn(0f, 1f)
        val useMotion = motion && !usePrevOnly && phase > 0.001f && phase < 0.999f
        if (useMotion && !motionValid) estimateMotion()

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glViewport(0, 0, outWidth, outHeight)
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
        GlUtil.check("renderOutput")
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
        frames.forEach { it.release() }
        lumas.forEach { it.release() }
        mvRaw?.release()
        mvSmooth?.release()
        listOf(copyProgram, compositeProgram, lumaProgram, searchProgram, smoothProgram)
            .filter { it != 0 }
            .forEach { GLES20.glDeleteProgram(it) }
        GLES20.glDeleteTextures(1, intArrayOf(oesTexture), 0)
    }
}
