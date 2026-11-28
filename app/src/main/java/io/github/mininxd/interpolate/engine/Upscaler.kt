package io.github.mininxd.interpolate.engine

import android.opengl.GLES20
import io.github.mininxd.interpolate.engine.ai.AiUpscaler
import io.github.mininxd.interpolate.engine.ai.UpscaleModel
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Tile-based super-resolution of each finished output frame.
 *
 * The interpolated frame is rendered into [base] (source size), read back once, cut into
 * [UpscaleModel.TILE]-pixel tiles with a [PAD]-pixel overlap, and each tile goes through the
 * network. The 4x result of every tile is uploaded to a 512x512 texture (mipmapped, so a smaller
 * encoder size is filtered cleanly) and only its centre is drawn into the matching rectangle of the
 * encoder surface. Memory stays at one source-size readback plus one tile, whatever the output size.
 */
internal class Upscaler(
    private val srcWidth: Int,
    private val srcHeight: Int,
    private val outWidth: Int,
    private val outHeight: Int,
    private val net: AiUpscaler,
) {
    val base = RenderTarget(srcWidth, srcHeight)
    private val frame: ByteBuffer = ByteBuffer.allocateDirect(srcWidth * srcHeight * 4).order(ByteOrder.nativeOrder())
    private val tileIn = FloatArray(IN * IN * 3)
    private val tileBytes: ByteBuffer = ByteBuffer.allocateDirect(OUT * OUT * 4).order(ByteOrder.nativeOrder())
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

    /** Tiles per frame, for progress and ETA. */
    val tilesPerFrame = cells(srcWidth) * cells(srcHeight)

    init {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        tileTexture = t[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tileTexture)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, OUT, OUT, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)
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

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glViewport(0, 0, outWidth, outHeight)
        GLES20.glDisable(GLES20.GL_BLEND)
        val sx = outWidth.toDouble() / srcWidth
        val sy = outHeight.toDouble() / srcHeight
        var y0 = 0
        while (y0 < srcHeight) {
            val ch = minOf(CORE, srcHeight - y0)
            var x0 = 0
            while (x0 < srcWidth) {
                if (isCancelled()) throw kotlin.coroutines.cancellation.CancellationException("Cancelled")
                val cw = minOf(CORE, srcWidth - x0)
                fillTile(x0 - PAD, y0 - PAD)
                upload(net.upscale(tileIn))
                // Destination rectangle in encoder pixels, top-down; edges rounded once so tiles meet exactly.
                val dx0 = Math.round(x0 * sx).toInt()
                val dx1 = Math.round((x0 + cw) * sx).toInt()
                val dy0 = Math.round(y0 * sy).toInt()
                val dy1 = Math.round((y0 + ch) * sy).toInt()
                if (dx1 > dx0 && dy1 > dy0) {
                    GLES20.glViewport(dx0, outHeight - dy1, dx1 - dx0, dy1 - dy0)
                    drawCore(cw, ch)
                }
                x0 += CORE
            }
            y0 += CORE
        }
        GLES20.glViewport(0, 0, outWidth, outHeight)
        GlUtil.check("Upscaler present")
    }

    /** Copies the source tile whose top-left corner is ([left], [top]) into [tileIn], edges clamped. */
    private fun fillTile(left: Int, top: Int) {
        val inv = 1f / 255f
        var d = 0
        for (ty in 0 until IN) {
            val y = (top + ty).coerceIn(0, srcHeight - 1)
            val row = (srcHeight - 1 - y) * srcWidth * 4 // GL rows are bottom-up
            for (tx in 0 until IN) {
                val x = (left + tx).coerceIn(0, srcWidth - 1)
                val s = row + x * 4
                tileIn[d] = (frame.get(s).toInt() and 0xFF) * inv
                tileIn[d + 1] = (frame.get(s + 1).toInt() and 0xFF) * inv
                tileIn[d + 2] = (frame.get(s + 2).toInt() and 0xFF) * inv
                d += 3
            }
        }
    }

    /** Uploads a 512x512 NHWC result top-down (texture row 0 = top of the tile) and rebuilds mips. */
    private fun upload(rgb: FloatArray) {
        var s = 0
        var d = 0
        repeat(OUT * OUT) {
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
        GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, OUT, OUT, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, tileBytes)
        GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D)
    }

    /** Draws the centre ([cw] x [ch] source pixels, i.e. 4x that in the tile) into the current viewport. */
    private fun drawCore(cw: Int, ch: Int) {
        GLES20.glUseProgram(program)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tileTexture)
        GLES20.glUniform1i(uTex, 0)
        val p = PAD * SCALE.toFloat() / OUT
        GLES20.glUniform2f(uMin, p, p)
        GLES20.glUniform2f(uMax, p + cw * SCALE.toFloat() / OUT, p + ch * SCALE.toFloat() / OUT)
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

    fun release() {
        base.release()
        GLES20.glDeleteTextures(1, intArrayOf(tileTexture), 0)
        GLES20.glDeleteProgram(program)
    }

    companion object {
        private const val IN = UpscaleModel.TILE
        private const val SCALE = UpscaleModel.SCALE
        private const val OUT = IN * SCALE
        /** Overlap on each side of a tile, in source pixels; hides seams between tiles. */
        const val PAD = 12
        private const val CORE = IN - 2 * PAD

        private fun cells(size: Int) = (size + CORE - 1) / CORE

        fun tilesPerFrame(width: Int, height: Int) = cells(width) * cells(height)
    }
}
