package io.github.mininxd.interpolate.engine.ai

/**
 * Frame interpolation networks the app can download on demand. Files are pinned by SHA-256 and
 * stored in the app's private files directory, so each model is downloaded only once.
 */
enum class AiModel(
    override val displayName: String,
    override val fileName: String,
    override val url: String,
    override val sha256: String,
    override val sizeBytes: Long,
    val inputWidth: Int,
    val inputHeight: Int,
    override val license: String,
    /** Approximate peak memory of one CPU inference, measured with LiteRT's XNNPACK backend. */
    override val workingMemoryBytes: Long,
) : ModelFile {
    RIFE(
        displayName = "RIFE 4.25 Lite",
        fileName = "rife-4.25-lite-576p.tflite",
        url = "https://huggingface.co/Hawkynt/mediadroid-models/resolve/main/rife-4.25-lite-576p.tflite",
        sha256 = "42e8dca0e7850452d69c5f94f57b95c1bcf2f82aac064d37a81c8afabd9d32d6",
        sizeBytes = 28_536_092L,
        inputWidth = 768,
        inputHeight = 640,
        license = "MIT",
        workingMemoryBytes = 650L shl 20,
    ),
    FILM(
        displayName = "FILM",
        fileName = "film-512-fp16.tflite",
        url = "https://raw.githubusercontent.com/egemenertugrul/frame-interpolation-tflite-unity/main/" +
            "FILM_TFLite_UnityProject/Assets/StreamingAssets/model_512_quant_float16.tflite",
        sha256 = "3a201916658277ed6e7626d93a6ee117a47b04bc1986579600a90feabfe05eb4",
        sizeBytes = 70_563_872L,
        inputWidth = 512,
        inputHeight = 512,
        license = "Apache-2.0",
        workingMemoryBytes = 2600L shl 20,
    ),
}

/** The accelerator a model actually ended up on. */
enum class AiBackend(val label: String) {
    NPU("NPU"),
    GPU("GPU"),
    GPU_CPU("GPU + CPU"),
    CPU("CPU"),
}
