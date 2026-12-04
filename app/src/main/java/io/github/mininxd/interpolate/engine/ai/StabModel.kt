package io.github.mininxd.interpolate.engine.ai

/**
 * Optical-flow network used by the AI stabilization method (Experimental, app 1.3). The file is
 * pinned by SHA-256 and stored in the app's private files directory, so it is downloaded only
 * once, like every other [ModelFile].
 *
 * Model contract (fixed): two float32 NHWC inputs `img0` / `img1` of [1, 256, 320, 3] RGB in
 * 0..1 (rows top to bottom) and one float32 output [1, 256, 320, 2] holding the flow in pixel
 * units (dx, dy) at 320x256, dy positive downward in image space. A conversion with a single
 * concatenated 6-channel input is also accepted by AiFlowEstimator.
 */
enum class StabModel(
    override val displayName: String,
    override val fileName: String,
    override val url: String,
    override val sha256: String,
    override val sizeBytes: Long,
    /** Network input width in pixels (flow is estimated at this size). */
    val inputWidth: Int,
    /** Network input height in pixels. */
    val inputHeight: Int,
    override val license: String,
    /** Approximate peak memory of one CPU inference. */
    override val workingMemoryBytes: Long,
) : ModelFile {
    /**
     * SpyNet (Ranjan & Black 2017) converted to LiteRT for global-motion estimation.
     *
     * Converted in-house from sniklaus/pytorch-spynet (sintel-final weights) and hosted on this
     * repo's `models` branch, pinned by commit like the Real-ESRGAN anime model. The conversion
     * was validated against the PyTorch reference (mean absolute flow difference < 0.0001 px).
     * Buffers must be bound by name: the file's tensor order is img1 first, img0 second.
     */
    SPYNET(
        displayName = "SpyNet (stabilization)",
        fileName = "spynet-stabilization.tflite",
        url = "https://raw.githubusercontent.com/mininxd/interpolate-app/" +
            "17bfc6bc5252e2e3ac9d1c7da1001aaa25fbb860/stabilize/spynet-stabilization.tflite",
        sha256 = "b00df8a868a43fd3205ed09085a77313c7a8666789bca2623464cc16068a930e",
        sizeBytes = 6_618_004L,
        inputWidth = 320,
        inputHeight = 256,
        license = "Research weights (SpyNet); see README",
        // Estimate (not measured): SpyNet is a small coarse-to-fine network (~1.2M weights);
        // fp32 activations at 320x256 stay well below the interpolation networks.
        workingMemoryBytes = 150L shl 20,
    ),
    ;

    companion object {
        val DEFAULT = SPYNET
    }
}
