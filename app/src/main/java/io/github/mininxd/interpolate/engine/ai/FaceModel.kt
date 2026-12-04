package io.github.mininxd.interpolate.engine.ai

/**
 * Face restoration networks the app can download on demand (Experimental face enhancement,
 * issue #4). Files are pinned by SHA-256 and stored in the app's private files directory, so
 * each model is downloaded only once.
 */
enum class FaceModel(
    override val displayName: String,
    override val fileName: String,
    override val url: String,
    override val sha256: String,
    override val sizeBytes: Long,
    /** Square input/output edge of the network, in pixels. */
    val size: Int,
    override val license: String,
    /** Approximate peak memory of one inference. */
    override val workingMemoryBytes: Long,
) : ModelFile {
    /**
     * GFPGAN v1.4 (fp16 LiteRT export from litert-community; the issue's NarinAhir repo is a
     * re-upload of the same conversion). I/O verified by parsing the .tflite: a single input
     * [1, 3, 512, 512] NCHW float32 in [-1, 1] and a single output of the same shape/range
     * (denormalize with (x + 1) * 127.5). The input must be an FFHQ-style aligned frontal face
     * crop; see engine/FaceEnhancer for the (simplified) alignment this app does.
     * SHA-256 and size below were computed from the actual download on 2026-12-04.
     */
    GFPGAN(
        displayName = "GFPGAN v1.4",
        fileName = "gfpgan-v1.4-fp16.tflite",
        url = "https://huggingface.co/litert-community/GFPGAN-v1.4-LiteRT/resolve/main/gfpgan_fp16.tflite",
        sha256 = "6b792e1c33eb93b8115c57086042a440adf4072c60349d85beb266821d2b3dfe",
        sizeBytes = 431_493_712L,
        size = 512,
        license = "Apache-2.0",
        // Estimate (not measured): the fp16 weights alone are ~412 MiB on disk; a 512x512
        // StyleGAN2 generator pass with fp32 LiteRT buffers is expected to peak well above 1 GB.
        workingMemoryBytes = 1200L shl 20,
    ),
    ;

    companion object {
        val DEFAULT = GFPGAN
    }
}
