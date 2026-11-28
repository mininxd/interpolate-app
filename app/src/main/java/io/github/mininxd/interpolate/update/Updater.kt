package io.github.mininxd.interpolate.update

import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.os.Build
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlin.coroutines.cancellation.CancellationException

/** A GitHub release that carries an APK and its SHA256SUMS.txt. */
data class ReleaseInfo(
    val tag: String,
    val version: String,
    val name: String,
    val notes: String,
    val url: String,
    val apkName: String,
    val apkUrl: String,
    val apkSize: Long,
    val sumsUrl: String?,
)

/**
 * In-app updates from GitHub Releases: no browser involved. The latest release is read from the
 * public API, its APK is downloaded into the app's cache, checked against the release's
 * SHA256SUMS.txt and handed to [PackageInstaller]. Android then asks the user to confirm.
 */
object Updater {
    const val REPO = "mininxd/interpolate-app"
    private const val API = "https://api.github.com/repos/$REPO/releases/latest"

    fun installedVersion(context: Context): String =
        runCatching { context.packageManager.getPackageInfo(context.packageName, 0).versionName }.getOrNull() ?: "0"

    /** Reads the latest published release. Throws on network or API errors. */
    fun fetchLatest(): ReleaseInfo {
        val json = JSONObject(httpGetText(API))
        val tag = json.getString("tag_name")
        val assets = json.optJSONArray("assets")
        var apk: JSONObject? = null
        var sums: JSONObject? = null
        if (assets != null) {
            for (i in 0 until assets.length()) {
                val a = assets.getJSONObject(i)
                val n = a.optString("name")
                if (n.endsWith(".apk", ignoreCase = true) && apk == null) apk = a
                if (n.equals("SHA256SUMS.txt", ignoreCase = true)) sums = a
            }
        }
        apk ?: throw IOException("The latest release ($tag) has no APK")
        return ReleaseInfo(
            tag = tag,
            version = tag.removePrefix("v").removePrefix("V"),
            name = json.optString("name").ifBlank { tag },
            notes = json.optString("body"),
            url = json.optString("html_url"),
            apkName = apk.getString("name"),
            apkUrl = apk.getString("browser_download_url"),
            apkSize = apk.optLong("size"),
            sumsUrl = sums?.optString("browser_download_url"),
        )
    }

    /** True when [candidate] is a higher dotted version than [installed] ("1.10" > "1.9"). */
    fun isNewer(candidate: String, installed: String): Boolean {
        val a = parts(candidate)
        val b = parts(installed)
        for (i in 0 until maxOf(a.size, b.size)) {
            val x = a.getOrElse(i) { 0 }
            val y = b.getOrElse(i) { 0 }
            if (x != y) return x > y
        }
        return false
    }

    private fun parts(v: String) = v.trim().split('.', '-', '+').map { p -> p.takeWhile { it.isDigit() }.toIntOrNull() ?: 0 }

    /**
     * Downloads the release APK to the cache and verifies it. A release without SHA256SUMS.txt, or
     * whose checksum does not match, is rejected.
     */
    fun download(context: Context, release: ReleaseInfo, onProgress: (Float) -> Unit, isCancelled: () -> Boolean): File {
        val sumsUrl = release.sumsUrl ?: throw IOException("The release has no SHA256SUMS.txt, so the download can't be verified")
        val expected = parseSums(httpGetText(sumsUrl))[release.apkName]
            ?: throw IOException("SHA256SUMS.txt has no entry for ${release.apkName}")
        val dir = File(context.cacheDir, "updates").apply { mkdirs() }
        dir.listFiles()?.forEach { it.delete() }
        val out = File(dir, "update.apk")
        val conn = open(release.apkUrl)
        try {
            val total = conn.contentLengthLong.takeIf { it > 0 } ?: release.apkSize
            val md = MessageDigest.getInstance("SHA-256")
            conn.inputStream.use { input ->
                out.outputStream().use { output ->
                    val buf = ByteArray(128 * 1024)
                    var done = 0L
                    while (true) {
                        if (isCancelled()) throw CancellationException("Cancelled")
                        val n = input.read(buf)
                        if (n < 0) break
                        output.write(buf, 0, n)
                        md.update(buf, 0, n)
                        done += n
                        if (total > 0) onProgress((done.toFloat() / total).coerceIn(0f, 1f))
                    }
                }
            }
            val actual = md.digest().joinToString("") { "%02x".format(it) }
            if (!actual.equals(expected, ignoreCase = true)) {
                out.delete()
                throw IOException("Checksum mismatch: the download doesn't match SHA256SUMS.txt")
            }
            return out
        } catch (e: Exception) {
            out.delete()
            throw e
        } finally {
            conn.disconnect()
        }
    }

    /** "hash  name" lines, as written by sha256sum (an optional '*' marks binary mode). */
    internal fun parseSums(text: String): Map<String, String> = text.lineSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() }
        .mapNotNull { line ->
            val parts = line.split(Regex("\\s+"), limit = 2)
            if (parts.size != 2 || parts[0].length != 64) null
            else parts[1].trimStart('*').substringAfterLast('/') to parts[0].lowercase()
        }
        .toMap()

    /** True when Android lets this app install packages (the "Install unknown apps" setting). */
    fun canInstall(context: Context): Boolean = context.packageManager.canRequestPackageInstalls()

    /** Opens the system screen where the user allows this app to install updates. */
    fun installPermissionIntent(context: Context): Intent =
        Intent(android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, android.net.Uri.parse("package:${context.packageName}"))
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)

    /** Streams [apk] into a PackageInstaller session; [InstallReceiver] shows Android's confirmation. */
    fun install(context: Context, apk: File) {
        val installer = context.packageManager.packageInstaller
        val params = PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL).apply {
            setAppPackageName(context.packageName)
            if (Build.VERSION.SDK_INT >= 31) setRequireUserAction(PackageInstaller.SessionParams.USER_ACTION_REQUIRED)
        }
        val id = installer.createSession(params)
        installer.openSession(id).use { session ->
            apk.inputStream().use { input ->
                session.openWrite("update.apk", 0, apk.length()).use { out ->
                    input.copyTo(out, 1 shl 20)
                    session.fsync(out)
                }
            }
            val intent = Intent(context, InstallReceiver::class.java).setAction(InstallReceiver.ACTION)
            val flags = PendingIntent.FLAG_UPDATE_CURRENT or (if (Build.VERSION.SDK_INT >= 31) PendingIntent.FLAG_MUTABLE else 0)
            val pending = PendingIntent.getBroadcast(context, id, intent, flags)
            session.commit(pending.intentSender)
        }
    }

    private fun httpGetText(url: String): String {
        val conn = open(url)
        try {
            return conn.inputStream.bufferedReader().use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    private fun open(start: String): HttpURLConnection {
        var url = URL(start)
        var redirects = 0
        while (true) {
            val conn = (url.openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 30_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "Interpolate-Android")
                setRequestProperty("Accept", "application/vnd.github+json, application/octet-stream, */*")
            }
            val code = conn.responseCode
            if (code in 300..399 && redirects < 8) {
                val location = conn.getHeaderField("Location") ?: throw IOException("Redirect without location")
                conn.disconnect()
                url = URL(url, location)
                redirects++
                continue
            }
            if (code == HttpURLConnection.HTTP_NOT_FOUND && start.startsWith("https://api.github.com")) {
                conn.disconnect()
                throw IOException("No published release yet")
            }
            if (code != HttpURLConnection.HTTP_OK) {
                conn.disconnect()
                throw IOException(if (code == 403) "GitHub rate limit reached, try again later" else "HTTP $code")
            }
            return conn
        }
    }
}
