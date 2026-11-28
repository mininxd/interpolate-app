package io.github.mininxd.interpolate.engine.ai

import android.content.Context
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.zip.ZipFile
import kotlin.coroutines.cancellation.CancellationException

/** Downloads, verifies and caches [ModelFile]s (interpolation and upscaling networks). */
object ModelStore {
    private fun dir(context: Context) = File(context.filesDir, "models").apply { mkdirs() }

    fun file(context: Context, model: ModelFile) = File(dir(context), model.fileName)

    fun isReady(context: Context, model: ModelFile): Boolean {
        val f = file(context, model)
        return f.isFile && f.length() == model.sizeBytes
    }

    /**
     * Returns the verified model file, downloading it first if needed. Zipped models are verified
     * as an archive, extracted and verified again. [onProgress] receives a 0..1 fraction.
     * Throws [CancellationException] when [isCancelled].
     */
    fun ensure(
        context: Context,
        model: ModelFile,
        onProgress: (Float) -> Unit,
        isCancelled: () -> Boolean,
    ): File {
        val target = file(context, model)
        if (isReady(context, model)) return target
        val part = File(target.parentFile, target.name + ".part")
        val archive = File(target.parentFile, target.name + ".zip.part")
        var lastError: Exception? = null
        repeat(3) { attempt ->
            part.delete()
            archive.delete()
            try {
                val entry = model.archiveEntry
                if (entry == null) {
                    download(model, part, onProgress, isCancelled)
                } else {
                    download(model, archive, onProgress, isCancelled)
                    verify(archive, model.archiveSha256!!, model.displayName)
                    extract(archive, entry, part)
                    archive.delete()
                }
                verify(part, model.sha256, model.displayName)
                if (!part.renameTo(target)) throw IOException("Could not store ${model.displayName}")
                return target
            } catch (e: CancellationException) {
                part.delete()
                archive.delete()
                throw e
            } catch (e: Exception) {
                lastError = e
                part.delete()
                archive.delete()
                if (attempt < 2) Thread.sleep(1500L * (attempt + 1))
            }
        }
        throw IOException("Could not download ${model.displayName}: ${lastError?.message}", lastError)
    }

    private fun verify(file: File, expected: String, name: String) {
        if (!sha256(file).equals(expected, ignoreCase = true)) throw IOException("Checksum mismatch for $name")
    }

    private fun extract(archive: File, entry: String, out: File) {
        ZipFile(archive).use { zip ->
            val e = zip.getEntry(entry) ?: throw IOException("Missing $entry in archive")
            zip.getInputStream(e).use { input -> out.outputStream().use { input.copyTo(it, 1 shl 20) } }
        }
    }

    private fun download(model: ModelFile, out: File, onProgress: (Float) -> Unit, isCancelled: () -> Boolean) {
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
            val total = conn.contentLengthLong.takeIf { it > 0 } ?: model.downloadBytes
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
