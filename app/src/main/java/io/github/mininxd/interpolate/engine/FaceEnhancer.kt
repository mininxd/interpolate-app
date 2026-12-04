package io.github.mininxd.interpolate.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.PointF
import android.graphics.Rect
import android.media.FaceDetector
import android.opengl.GLES20
import io.github.mininxd.interpolate.engine.ai.AiFaceEnhancer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Experimental GFPGAN face enhancement of each finished output frame (issue #4).
 *
 * Like [Upscaler], frames are composed at source size into [base] first. [present] reads the
 * frame back once, enhances it on the CPU and draws the result into the destination
 * framebuffer (the encoder surface, or the upscaler's own [Upscaler.base] when upscaling is
 * also on, so enhancement runs before the upscale tiles).
 *
 * Per frame, the enhancement is deliberately simple (and labelled Experimental in the UI):
 * the platform [FaceDetector] finds faces, only the largest one is taken, an axis-aligned
 * square crop is built from its eye midpoint and eye distance (side ≈ 3.2 × eye distance, eyes
 * shifted above the crop centre, roughly the GFPGAN/FFHQ framing — no landmark-based rotation
 * or similarity warp), the crop is resized to the network size, run through GFPGAN, resized
 * back and pasted in with a feathered elliptical mask so the seam blends into the frame.
 * Frames without a confident frontal face pass through unchanged.
 */
internal class FaceEnhancer(
    private val srcWidth: Int,
    private val srcHeight: Int,
    private val net: AiFaceEnhancer,
) {
    val base = RenderTarget(srcWidth, srcHeight)

    private val frame: ByteBuffer = ByteBuffer.allocateDirect(srcWidth * srcHeight * 4).order(ByteOrder.nativeOrder())
    private val frameBytes: ByteBuffer = ByteBuffer.allocateDirect(srcWidth * srcHeight * 4).order(ByteOrder.nativeOrder())
    private val program = GlUtil.program(Shaders.VERTEX, Shaders.UPSCALE_TILE)
    private val texture: Int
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

    init {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        texture = t[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, srcWidth, srcHeight, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GlUtil.check("FaceEnhancer init")
    }

    /**
     * Enhances [base] and draws it into framebuffer [destFbo] at [destW]x[destH]
     * (framebuffer 0 is the encoder surface).
     */
    fun present(destFbo: Int, destW: Int, destH: Int, isCancelled: () -> Boolean) {
        base.bind()
        frame.clear()
        GLES20.glReadPixels(0, 0, srcWidth, srcHeight, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, frame)
        GlUtil.check("FaceEnhancer read")

        val bitmap = bitmapFromGl(frame, srcWidth, srcHeight)
        val enhanced = enhanceFrame(bitmap, isCancelled)
        upload(enhanced)
        if (enhanced !== bitmap) enhanced.recycle()
        bitmap.recycle()

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, destFbo)
        GLES20.glViewport(0, 0, destW, destH)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glUseProgram(program)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glUniform1i(uTex, 0)
        GLES20.glUniform2f(uMin, 0f, 0f)
        GLES20.glUniform2f(uMax, 1f, 1f)
        GLES20.glUniformMatrix4fv(uTexMatrix, 1, false, GlUtil.IDENTITY, 0)
        quad.position(0)
        GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(0)
        quad.position(2)
        GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(1)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GlUtil.check("FaceEnhancer present")
    }

    /** GL RGBA readback (bottom-up rows) -> mutable ARGB_8888 bitmap (top-down rows). */
    private fun bitmapFromGl(buf: ByteBuffer, w: Int, h: Int): Bitmap {
        val pixels = IntArray(w * h)
        for (y in 0 until h) {
            var s = (h - 1 - y) * w * 4
            var d = y * w
            repeat(w) {
                val r = buf.get(s).toInt() and 0xFF
                val g = buf.get(s + 1).toInt() and 0xFF
                val b = buf.get(s + 2).toInt() and 0xFF
                pixels[d] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                s += 4
                d++
            }
        }
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        return bmp
    }

    /** Uploads a bitmap (top-down rows, the tile shader's convention) to [texture]. */
    private fun upload(bitmap: Bitmap) {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        var d = 0
        for (px in pixels) {
            frameBytes.put(d, ((px shr 16) and 0xFF).toByte())
            frameBytes.put(d + 1, ((px shr 8) and 0xFF).toByte())
            frameBytes.put(d + 2, (px and 0xFF).toByte())
            frameBytes.put(d + 3, -1)
            d += 4
        }
        frameBytes.position(0)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, frameBytes)
    }

    /**
     * Runs GFPGAN on the largest detected face of [bitmap] and blends the result back in.
     * Returns [bitmap] itself when no usable face is found.
     */
    private fun enhanceFrame(bitmap: Bitmap, isCancelled: () -> Boolean): Bitmap {
        if (isCancelled()) throw kotlin.coroutines.cancellation.CancellationException("Cancelled")
        val w = bitmap.width
        val h = bitmap.height
        // FaceDetector needs an RGB_565 bitmap with an even width.
        val detW = if (w % 2 == 0) w else w - 1
        if (detW < MIN_FACE_FRAME) return bitmap
        val det = Bitmap.createBitmap(detW, h, Bitmap.Config.RGB_565)
        Canvas(det).drawBitmap(bitmap, null, Rect(0, 0, detW, h), null)
        val detector = FaceDetector(detW, h, MAX_FACES)
        // FaceDetector fills a Java Face[]; Kotlin needs the unchecked cast from Array<Face?>.
        @Suppress("UNCHECKED_CAST")
        val faces = arrayOfNulls<FaceDetector.Face>(MAX_FACES) as Array<FaceDetector.Face>
        val count = runCatching { detector.findFaces(det, faces) }.getOrDefault(0)
        det.recycle()
        if (count <= 0) return bitmap

        var best: FaceDetector.Face? = null
        var bestEyes = 0f
        for (i in 0 until count) {
            val f = faces[i] ?: continue
            val e = f.eyesDistance()
            if (e > bestEyes) {
                bestEyes = e
                best = f
            }
        }
        val face = best ?: return bitmap
        val scaleX = w.toFloat() / detW
        val mid = PointF()
        face.midPoint(mid)
        val eyes = bestEyes * scaleX
        if (eyes < 4f) return bitmap
        val side = (CROP_PER_EYE_DISTANCE * eyes).roundToInt().coerceIn(16, minOf(w, h))
        if (side < MIN_FACE_FRAME) return bitmap
        // Crop centre: eye midpoint shifted down so the eyes sit above the centre of the square,
        // approximating the FFHQ framing GFPGAN was trained on.
        val cx = mid.x * scaleX
        val cy = mid.y + CROP_EYE_DROP * eyes
        val left = (cx - side / 2f).roundToInt().coerceIn(0, w - side)
        val top = (cy - side / 2f).roundToInt().coerceIn(0, h - side)

        val size = net.model.size
        val crop = Bitmap.createBitmap(bitmap, left, top, side, side)
        val scaled = Bitmap.createScaledBitmap(crop, size, size, true)
        if (scaled !== crop) crop.recycle()
        val cropPixels = IntArray(size * size)
        scaled.getPixels(cropPixels, 0, size, 0, 0, size, size)
        scaled.recycle()

        // Bitmap RGB -> NCHW float in [-1, 1].
        val plane = size * size
        val input = FloatArray(plane * 3)
        for (i in 0 until plane) {
            val px = cropPixels[i]
            input[i] = ((px shr 16) and 0xFF) / 127.5f - 1f
            input[plane + i] = ((px shr 8) and 0xFF) / 127.5f - 1f
            input[2 * plane + i] = (px and 0xFF) / 127.5f - 1f
        }
        if (isCancelled()) throw kotlin.coroutines.cancellation.CancellationException("Cancelled")
        val out = net.restore(input)

        // NCHW float in [-1, 1] -> bitmap, resized back to the crop size.
        val enhPixels = IntArray(plane)
        for (i in 0 until plane) {
            val r = channel((out[i] + 1f) * 127.5f)
            val g = channel((out[plane + i] + 1f) * 127.5f)
            val b = channel((out[2 * plane + i] + 1f) * 127.5f)
            enhPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        val enh = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        enh.setPixels(enhPixels, 0, size, 0, 0, size, size)
        val back = Bitmap.createScaledBitmap(enh, side, side, true)
        if (back !== enh) enh.recycle()
        val backPixels = IntArray(side * side)
        back.getPixels(backPixels, 0, side, 0, 0, side, side)
        back.recycle()

        // Paste back with a feathered elliptical mask (alpha 1 inside r = 0.7, 0 at r = 1).
        val framePixels = IntArray(w * h)
        bitmap.getPixels(framePixels, 0, w, 0, 0, w, h)
        val half = side / 2f
        for (y in 0 until side) {
            val ny = (y + 0.5f - half) / half
            for (x in 0 until side) {
                val nx = (x + 0.5f - half) / half
                val r = sqrt(nx * nx + ny * ny)
                if (r >= 1f) continue
                val a = if (r <= FEATHER_INNER) 1f else {
                    val t = ((1f - r) / (1f - FEATHER_INNER)).coerceIn(0f, 1f)
                    t * t * (3f - 2f * t)
                }
                val dstIdx = (top + y) * w + (left + x)
                val src = backPixels[y * side + x]
                val dst = framePixels[dstIdx]
                val rr = blendChannel((dst shr 16) and 0xFF, (src shr 16) and 0xFF, a)
                val gg = blendChannel((dst shr 8) and 0xFF, (src shr 8) and 0xFF, a)
                val bb = blendChannel(dst and 0xFF, src and 0xFF, a)
                framePixels[dstIdx] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
            }
        }
        bitmap.setPixels(framePixels, 0, w, 0, 0, w, h)
        return bitmap
    }

    private fun channel(v: Float): Int = v.roundToInt().coerceIn(0, 255)

    private fun blendChannel(dst: Int, src: Int, a: Float): Int =
        (dst + (src - dst) * a).roundToInt().coerceIn(0, 255)

    fun release() {
        base.release()
        GLES20.glDeleteTextures(1, intArrayOf(texture), 0)
        GLES20.glDeleteProgram(program)
    }

    private companion object {
        const val MAX_FACES = 4
        const val MIN_FACE_FRAME = 64
        /** Crop side as a multiple of the eye distance (FFHQ-style framing). */
        const val CROP_PER_EYE_DISTANCE = 3.2f
        /** How far below the eye midpoint the crop centre sits, in eye distances. */
        const val CROP_EYE_DROP = 0.35f
        /** Elliptical mask radius (normalised) inside which the enhanced face is fully opaque. */
        const val FEATHER_INNER = 0.7f
    }
}
