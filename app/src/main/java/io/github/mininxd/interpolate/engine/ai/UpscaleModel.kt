package io.github.mininxd.interpolate.engine.ai

/**
 * Real-ESRGAN super-resolution networks (BSD-3-Clause). All take 128x128 RGB tiles in 0..1 and
 * return 4x tiles (512x512); [outputNchw] marks the conversion that returns channels first.
 */
enum class UpscaleModel(
    override val displayName: String,
    override val fileName: String,
    override val url: String,
    override val sha256: String,
    override val sizeBytes: Long,
    val outputNchw: Boolean,
    override val workingMemoryBytes: Long,
    /** Source page shown in the README; the app only needs [url]. */
    val source: String,
    override val archiveEntry: String? = null,
    override val archiveSha256: String? = null,
    private val archiveBytes: Long = 0L,
) : ModelFile {
    GENERAL_X4V3(
        displayName = "realesr-general-x4v3",
        fileName = "realesr-general-x4v3.tflite",
        url = "https://huggingface.co/litert-community/real-esrgan-x4v3-litert/resolve/" +
            "0a6fc35ba3e34e80b53f43089c1d2b612d33bea9/realesr_general_x4v3.tflite",
        sha256 = "6d597b46d812ada42bdde641ec6e78c0ef0b78ff5a825fcfd74b9a1b3bcbe9a4",
        sizeBytes = 3_549_456L,
        outputNchw = true,
        workingMemoryBytes = 200L shl 20,
        source = "https://huggingface.co/litert-community/real-esrgan-x4v3-litert",
    ),
    X4PLUS(
        displayName = "RealESRGAN_x4plus",
        fileName = "realesrgan-x4plus.tflite",
        url = "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/" +
            "real_esrgan_x4plus/releases/v0.67.0/real_esrgan_x4plus-tflite-float.zip",
        sha256 = "9e0c0ca84e7fb847830c496c6daa7a3a2620592344e8f5acad5f071469c751e4",
        sizeBytes = 67_024_900L,
        outputNchw = false,
        workingMemoryBytes = 800L shl 20,
        source = "https://huggingface.co/qualcomm/Real-ESRGAN-x4plus",
        archiveEntry = "real_esrgan_x4plus-tflite-float/real_esrgan_x4plus.tflite",
        archiveSha256 = "83d959e4ddff1f0a7179f341fdc93f5426d82f6c075210c2b613d8d66ebf4389",
        archiveBytes = 62_130_503L,
    ),
    ANIME_6B(
        displayName = "RealESRGAN_x4plus_anime_6B",
        fileName = "realesrgan-x4plus-anime-6b.tflite",
        url = "https://raw.githubusercontent.com/mininxd/interpolate-app/" +
            "e39a80eb01b5d5a1d5d9b0fe3e94de2c99e74cbf/upscale/realesrgan_x4plus_anime_6b_128.tflite",
        sha256 = "f2500185ebd54306c0f986ac3279f1fb5f5feeaffe9630c26dbe038afbb3bf98",
        sizeBytes = 18_005_060L,
        outputNchw = false,
        workingMemoryBytes = 400L shl 20,
        source = "https://github.com/mininxd/interpolate-app/tree/models/upscale",
    ),
    ;

    override val license: String get() = "BSD-3-Clause"
    override val downloadBytes: Long get() = if (archiveEntry != null) archiveBytes else sizeBytes

    companion object {
        val DEFAULT = GENERAL_X4V3
        const val TILE = 128
        const val SCALE = 4
    }
}

/** Requested upscale factor. The encoder may cap the final size; see VideoInterpolator.planOutput. */
enum class UpscaleFactor(val factor: Int) {
    OFF(1),
    X2(2),
    X4(4),
}
