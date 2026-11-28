package io.github.mininxd.interpolate.engine

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import java.io.File

/** Publishes a finished MP4 into the shared Movies/Interpolate collection via MediaStore. */
object OutputStore {
    const val RELATIVE_DIR = "Movies/Interpolate"

    fun publish(context: Context, file: File, displayName: String): Uri {
        val resolver = context.contentResolver
        val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Interpolate")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(collection, values) ?: error("MediaStore refused to create the output file")
        try {
            resolver.openOutputStream(uri)?.use { out ->
                file.inputStream().use { it.copyTo(out, 1 shl 17) }
            } ?: error("Could not open output for writing")
            values.clear()
            values.put(MediaStore.Video.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return uri
        } catch (t: Throwable) {
            resolver.delete(uri, null, null)
            throw t
        }
    }

    fun outputName(sourceName: String, fps: Int): String {
        val stamp = java.text.SimpleDateFormat("yyyyMMdd_HHmmss", java.util.Locale.US).format(java.util.Date())
        val tag = "${fps}fps"
        val base = sourceName.substringBeforeLast('.')
        // Photo Picker URIs expose numeric ids instead of real names; use a timestamped name then.
        return if (base.isBlank() || base.all { it.isDigit() }) {
            "Interpolate_${stamp}_$tag.mp4"
        } else {
            "${base}_${tag}_$stamp.mp4"
        }
    }
}
