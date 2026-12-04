package io.github.mininxd.interpolate.engine

import android.opengl.GLES20
import io.github.mininxd.interpolate.engine.ai.AiUpscaler
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Tile-based super-resolution of each finished output frame.
 *
 * The interpolated frame is rendered into [base] (source size), read back once, cut into
 * [AiUpscaler.model] tile-sized tiles with a [PAD]-pixel overlap, and each tile goes through the
 * network. The result of every tile is uploaded to a texture of the model's output tile size
 * (mipmapped, so a smaller encoder size is filtered cleanly) and only its centre is drawn into
 * the matching rectangle of the destination. Memory stays at one source-size readback plus one
 * tile, whatever the output size — except for the multi-pass case below, which adds one
 * intermediate frame at the model's native scale.
 *
 * Each model has a native scale ([AiUpscaler.model] `scale`): when the requested factor is at or
 * below it, a single pass draws the native-scale tile output into the destination rectangle at
 * the requested factor (the mipmapped filtering handles the down-filter, which is how the 4x
 * Real-ESRGAN models have always served 2x). When the requested factor exceeds the native scale
 * (RealCUGAN-Pro: native 2x, requested 4x), the frame goes through the network twice at
 * framebuffer level: pass 1 produces a full frame at the native scale in an offscreen target,
 * pass 2 tiles that frame and draws it into the destination.
 */
internal class Upscaler(
    private val srcWidth: Int,
    private val srcHeight: Int,
    private val outWidth: Int,
    private val outHeight: Int,
    private val net: AiUpscaler,
    /** Upscale factor the user asked for (2 or 4); decides the number of network passes. */
    private val requestedFactor: Int,
) {
    val base = RenderTarget(srcWidth, srcHeight)

    private val inSize = net.model.tile
    private val nativeScale = net.model.scale
    private val outTile = inSize * nativeScale
    private val core = inSize - 2 * PAD

    /** Number of sequential network passes needed to reach [requestedFactor]. */
    private val passes: Int = run {
        var reached = nativeScale
        var count = 1
        while (reached < requestedFactor) {
            reached *= nativeScale
            count++
        }
        count
    }

    // Intermediate frame for multi-pass upscaling (native-scale size), null for a single pass.
    private val midTarget = if (passes > 1) RenderTarget(srcWidth * nativeScale, srcHeight * nativeScale) else null
    private val midFrame: ByteBuffer? = midTarget?.let {
        ByteBuffer.allocateDirect(it.width * it.height * 4).order(ByteOrder.nativeOrder())
    }

    private val frame: ByteBuffer = ByteBuffer.allocateDirect(srcWidth * srcHeight * 4).order(ByteOrder.nativeOrder())
    private val tileIn = FloatArray(inSize * inSize * 3)
    private val tileBytes: ByteBuffer = ByteBuffer.allocateDirect(outTile * outTile * 4).order(ByteOrder.nativeOrder())
    private val program = GlUtil.program(Shaders.VERTEX, Shaders.UPSCALE_TILE)
    private val tileTexture: Int
    private val quad = GlUtil.floatBuffer(
        floatArrayOf(
            -1f, -1f, 0f, 0f,
            1f, -1f, 1f, 0f,
            -1f, 1f, 0f, 1f,
            1f, 1f, 1f, 1f,
        ),
    )
    private val uTex = GLES20.glGetUniformLocation(program, "uTex")
    private val uMin = GLES20.glGetUniformLocation(program, "uMin")
    private val uMax = GLES20.glGetUniformLocation(program, "uMax")
    private val uTexMatrix = GLES20.glGetUniformLocation(program, "uTexMatrix")

    /** Tiles per frame (all passes), for progress and ETA. */
    val tilesPerFrame: Int = run {
        var total = cells(srcWidth) * cells(srcHeight)
        if (midTarget != null) total += cells(midTarget.width) * cells(midTarget.height)
        total
    }

    init {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        tileTexture = t[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tileTexture)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, outTile, outTile, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GlUtil.check("Upscaler init")
    }

    /** Upscales [base] into the encoder surface (framebuffer 0). [isCancelled] is checked per tile. */
    fun present(isCancelled: () -> Boolean) {
        base.bind()
        frame.clear()
        GLES20.glReadPixels(0, 0, srcWidth, srcHeight, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, frame)
        GlUtil.check("Upscaler read")

        val mid = midTarget
        if (mid == null) {
            runPass(frame, srcWidth, srcHeight, 0, outWidth, outHeight, isCancelled)
        } else {
            // Pass 1: source -> full frame at the model's native scale, offscreen.
            runPass(frame, srcWidth, srcHeight, mid.fbo, mid.width, mid.height, isCancelled)
            mid.bind()
            val mf = midFrame!!
            mf.clear()
            GLES20.glReadPixels(0, 0, mid.width, mid.height, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, mf)
            GlUtil.check("Upscaler mid read")
            // Pass 2: native-scale frame -> encoder surface at the requested factor.
            runPass(mf, mid.width, mid.height, 0, outWidth, outHeight, isCancelled)
        }
        GLES20.glViewport(0, 0, outWidth, outHeight)
        GlUtil.check("Upscaler present")
    }

    /**
     * Tiles the [w]x[h] RGBA pixels in [pixels] (GL bottom-up rows) through the network and draws
     * the results into framebuffer [destFbo] at [destW]x[destH].
     */
    private fun runPass(
        pixels: ByteBuffer,
        w: Int,
        h: Int,
        destFbo: Int,
        destW: Int,
        destH: Int,
        isCancelled: () -> Boolean,
    ) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, destFbo)
        GLES20.glViewport(0, 0, destW, destH)
        GLES20.glDisable(GLES20.GL_BLEND)
        val sx = destW.toDouble() / w
        val sy = destH.toDouble() / h
        var y0 = 0
        while (y0 < h) {
            val ch = minOf(core, h - y0)
            var x0 = 0
            while (x0 < w) {
                if (isCancelled()) throw kotlin.coroutines.cancellation.CancellationException("Cancelled")
                val cw = minOf(core, w - x0)
                fillTile(pixels, w, h, x0 - PAD, y0 - PAD)
                upload(net.upscale(tileIn))
                // Destination rectangle in destination pixels, top-down; edges rounded once so tiles meet exactly.
                val dx0 = Math.round(x0 * sx).toInt()
                val dx1 = Math.round((x0 + cw) * sx).toInt()
                val dy0 = Math.round(y0 * sy).toInt()
                val dy1 = Math.round((y0 + ch) * sy).toInt()
                if (dx1 > dx0 && dy1 > dy0) {
                    GLES20.glViewport(dx0, destH - dy1, dx1 - dx0, dy1 - dy0)
                    drawCore(cw, ch)
                }
                x0 += core
            }
            y0 += core
        }
    }

    /** Copies the source tile whose top-left corner is ([left], [top]) into [tileIn], edges clamped. */
    private fun fillTile(pixels: ByteBuffer, w: Int, h: Int, left: Int, top: Int) {
        val inv = 1f / 255f
        var d = 0
        for (ty in 0 until inSize) {
            val y = (top + ty).coerceIn(0, h - 1)
            val row = (h - 1 - y) * w * 4 // GL rows are bottom-up
            for (tx in 0 until inSize) {
                val x = (left + tx).coerceIn(0, w - 1)
                val s = row + x * 4
                tileIn[d] = (pixels.get(s).toInt() and 0xFF) * inv
                tileIn[d + 1] = (pixels.get(s + 1).toInt() and 0xFF) * inv
                tileIn[d + 2] = (pixels.get(s + 2).toInt() and 0xFF) * inv
                d += 3
            }
        }
    }

    /** Uploads the model's output tile (top-down: texture row 0 = top of the tile) and rebuilds mips. */
    private fun upload(rgb: FloatArray) {
        var s = 0
        var d = 0
        repeat(outTile * outTile) {
            tileBytes.put(d, byte(rgb[s]))
            tileBytes.put(d + 1, byte(rgb[s + 1]))
            tileBytes.put(d + 2, byte(rgb[s + 2]))
            tileBytes.put(d + 3, -1)
            s += 3
            d += 4
        }
        tileBytes.position(0)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tileTexture)
        GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, outTile, outTile, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, tileBytes)
        GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D)
    }

    /** Draws the centre ([cw] x [ch] source pixels, i.e. native-scale that in the tile) into the current viewport. */
    private fun drawCore(cw: Int, ch: Int) {
        GLES20.glUseProgram(program)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tileTexture)
        GLES20.glUniform1i(uTex, 0)
        val p = PAD * nativeScale.toFloat() / outTile
        GLES20.glUniform2f(uMin, p, p)
        GLES20.glUniform2f(uMax, p + cw * nativeScale.toFloat() / outTile, p + ch * nativeScale.toFloat() / outTile)
        GLES20.glUniformMatrix4fv(uTexMatrix, 1, false, GlUtil.IDENTITY, 0)
        quad.position(0)
        GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(0)
        quad.position(2)
        GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(1)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun byte(v: Float): Byte {
        val i = (v * 255f + 0.5f).toInt()
        return (if (i < 0) 0 else if (i > 255) 255 else i).toByte()
    }

    private fun cells(size: Int) = (size + core - 1) / core

    fun release() {
        base.release()
        midTarget?.release()
        GLES20.glDeleteTextures(1, intArrayOf(tileTexture), 0)
        GLES20.glDeleteProgram(program)
    }

    companion object {
        /** Overlap on each side of a tile, in source pixels; hides seams between tiles. */
        const val PAD = 12
    }
}
