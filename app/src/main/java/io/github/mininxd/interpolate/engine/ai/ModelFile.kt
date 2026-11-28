package io.github.mininxd.interpolate.engine.ai

/** A model file the app downloads once, verifies by SHA-256 and keeps in private storage. */
interface ModelFile {
    val displayName: String
    /** Name of the stored model file. */
    val fileName: String
    val url: String
    /** SHA-256 of the stored model file. */
    val sha256: String
    /** Size of the stored model file in bytes. */
    val sizeBytes: Long
    val license: String
    /** Approximate peak memory of one CPU inference. */
    val workingMemoryBytes: Long
    /** When the download is a zip archive: path of the model inside it. */
    val archiveEntry: String? get() = null
    /** When the download is a zip archive: SHA-256 of the archive itself. */
    val archiveSha256: String? get() = null
    /** Bytes transferred by the download (the archive size for zipped models). */
    val downloadBytes: Long get() = sizeBytes
}
