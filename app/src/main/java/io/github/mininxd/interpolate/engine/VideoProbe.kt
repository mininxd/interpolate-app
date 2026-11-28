package io.github.mininxd.interpolate.engine

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Size

data class VideoInfo(
    val uri: Uri,
    val name: String,
    val sizeBytes: Long,
    val width: Int,
    val height: Int,
    val rotation: Int,
    val durationUs: Long,
    val fps: Float?,
    val hasAudio: Boolean,
    val mime: String,
) {
    val displayWidth get() = if (rotation % 180 == 0) width else height
    val displayHeight get() = if (rotation % 180 == 0) height else width
}

object VideoProbe {
    fun probe(context: Context, uri: Uri): VideoInfo {
        var name = uri.lastPathSegment ?: "video"
        var size = -1L
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)
            ?.use { c ->
                if (c.moveToFirst()) {
                    c.getColumnIndex(OpenableColumns.DISPLAY_NAME).takeIf { it >= 0 }?.let { c.getString(it) }?.let { name = it }
                    c.getColumnIndex(OpenableColumns.SIZE).takeIf { it >= 0 && !c.isNull(it) }?.let { size = c.getLong(it) }
                }
            }

        val ex = MediaExtractor()
        try {
            ex.setDataSource(context, uri, null)
            var video: MediaFormat? = null
            var hasAudio = false
            for (i in 0 until ex.trackCount) {
                val f = ex.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/") && video == null) video = f
                if (mime.startsWith("audio/")) hasAudio = true
            }
            val v = video ?: throw IllegalArgumentException("This file has no video track")
            val duration = if (v.containsKey(MediaFormat.KEY_DURATION)) v.getLong(MediaFormat.KEY_DURATION) else 0L
            var fps: Float? = runCatching { v.getNumber(MediaFormat.KEY_FRAME_RATE)?.toFloat() }.getOrNull()
            if (fps == null || fps <= 0f) fps = frameRateFromCount(context, uri, duration)
            return VideoInfo(
                uri = uri,
                name = name,
                sizeBytes = size,
                width = v.getInteger(MediaFormat.KEY_WIDTH),
                height = v.getInteger(MediaFormat.KEY_HEIGHT),
                rotation = if (v.containsKey(MediaFormat.KEY_ROTATION)) v.getInteger(MediaFormat.KEY_ROTATION) else 0,
                durationUs = duration,
                fps = fps,
                hasAudio = hasAudio,
                mime = v.getString(MediaFormat.KEY_MIME) ?: "video/*",
            )
        } finally {
            ex.release()
        }
    }

    internal fun frameRateFromCount(context: Context, uri: Uri, durationUs: Long): Float? {
        if (durationUs <= 0) return null
        val r = MediaMetadataRetriever()
        return try {
            r.setDataSource(context, uri)
            val count = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toLongOrNull()
            count?.let { it * 1_000_000f / durationUs }
        } catch (_: Exception) {
            null
        } finally {
            r.release()
        }
    }

    fun thumbnail(context: Context, uri: Uri): Bitmap? =
        runCatching { context.contentResolver.loadThumbnail(uri, Size(720, 720), null) }.getOrNull()
            ?: runCatching {
                val r = MediaMetadataRetriever()
                try {
                    r.setDataSource(context, uri)
                    r.getScaledFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC, 720, 720)
                } finally {
                    r.release()
                }
            }.getOrNull()
}
