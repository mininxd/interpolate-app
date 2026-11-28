package io.github.mininxd.interpolate.engine.ai

import android.content.Context
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlin.coroutines.cancellation.CancellationException

/** Downloads, verifies and caches [AiModel] files. */
object ModelStore {
    private fun dir(context: Context) = File(context.filesDir, "models").apply { mkdirs() }

    fun file(context: Context, model: AiModel) = File(dir(context), model.fileName)

    fun isReady(context: Context, model: AiModel): Boolean {
        val f = file(context, model)
        return f.isFile && f.length() == model.sizeBytes
    }

    /**
     * Returns the verified model file, downloading it first if needed.
     * [onProgress] receives a 0..1 fraction. Throws [CancellationException] when [isCancelled].
     */
    fun ensure(
        context: Context,
        model: AiModel,
        onProgress: (Float) -> Unit,
        isCancelled: () -> Boolean,
    ): File {
        val target = file(context, model)
        if (isReady(context, model)) return target
        val part = File(target.parentFile, target.name + ".part")
        part.delete()
        var lastError: Exception? = null
        repeat(3) { attempt ->
            try {
                download(model, part, onProgress, isCancelled)
                val hash = sha256(part)
                if (!hash.equals(model.sha256, ignoreCase = true)) {
                    part.delete()
                    throw IOException("Checksum mismatch for ${model.displayName}")
                }
                if (!part.renameTo(target)) throw IOException("Could not store ${model.displayName}")
                return target
            } catch (e: CancellationException) {
                part.delete()
                throw e
            } catch (e: Exception) {
                lastError = e
                part.delete()
                if (attempt < 2) Thread.sleep(1500L * (attempt + 1))
            }
        }
        throw IOException("Could not download ${model.displayName}: ${lastError?.message}", lastError)
    }

    private fun download(model: AiModel, out: File, onProgress: (Float) -> Unit, isCancelled: () -> Boolean) {
        var url = URL(model.url)
        var conn: HttpURLConnection
        var redirects = 0
        while (true) {
            conn = (url.openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 30_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "Interpolate-Android")
            }
            val code = conn.responseCode
            if (code in 300..399 && redirects < 8) {
                val location = conn.getHeaderField("Location") ?: throw IOException("Redirect without location")
                conn.disconnect()
                url = URL(url, location)
                redirects++
                continue
            }
            if (code != HttpURLConnection.HTTP_OK) {
                conn.disconnect()
                throw IOException("HTTP $code")
            }
            break
        }
        try {
            val total = conn.contentLengthLong.takeIf { it > 0 } ?: model.sizeBytes
            conn.inputStream.use { input ->
                out.outputStream().use { output ->
                    val buf = ByteArray(256 * 1024)
                    var done = 0L
                    var lastReport = 0L
                    while (true) {
                        if (isCancelled()) throw CancellationException("Cancelled")
                        val n = input.read(buf)
                        if (n < 0) break
                        output.write(buf, 0, n)
                        done += n
                        if (done - lastReport > 512 * 1024) {
                            lastReport = done
                            onProgress((done.toFloat() / total).coerceIn(0f, 1f))
                        }
                    }
                }
            }
            onProgress(1f)
        } finally {
            conn.disconnect()
        }
    }

    private fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
