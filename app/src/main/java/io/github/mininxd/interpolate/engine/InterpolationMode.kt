package io.github.mininxd.interpolate.engine

import io.github.mininxd.interpolate.engine.ai.AiModel

/** Where a mode runs: OpenGL ES shaders only, or a neural network through LiteRT. */
enum class ModeFamily { CLASSIC, AI }

/**
 * The eight interpolation modes.
 *
 * [experimental] marks modes that are simplified or approximate versions of the technique they
 * are named after (see each mode's description string for exactly what is implemented).
 * [hasQualityOption] modes offer a speed/quality switch ([InterpolationOptions.highQuality]).
 */
enum class InterpolationMode(
    val family: ModeFamily,
    val experimental: Boolean,
    val model: AiModel? = null,
    val hasQualityOption: Boolean = false,
) {
    /** Frame Duplication (Nearest-Neighbor): repeats the nearest source frame. */
    DUPLICATE(ModeFamily.CLASSIC, experimental = false),

    /** Frame Blending (Linear / Cross-Dissolve). */
    BLEND(ModeFamily.CLASSIC, experimental = false),

    /**
     * Block Matching (MEMC / EPZS-style): 1/8 block search with motion-compensated warp.
     * High quality adds a candidate-based 1/4 refinement in both directions.
     */
    BLOCK_MATCHING(ModeFamily.CLASSIC, experimental = false, hasQualityOption = true),

    /** Classical Optical Flow: dense pyramidal Lucas-Kanade. */
    OPTICAL_FLOW(ModeFamily.CLASSIC, experimental = true),

    /** Phase-Based Interpolation: Riesz-pyramid phase shifting on luma (simplified). */
    PHASE_BASED(ModeFamily.CLASSIC, experimental = true),

    /**
     * Deep Optical Flow / Splatting: bidirectional dense flow, forward softmax splatting with a
     * brightness-constancy importance metric, hole filling. Uses classical flow, not a network.
     */
    SPLATTING(ModeFamily.CLASSIC, experimental = true),

    /** Intermediate Flow Estimation (IFNet / RIFE): RIFE 4.25 Lite. High quality = recursive. */
    RIFE(ModeFamily.AI, experimental = true, model = AiModel.RIFE, hasQualityOption = true),

    /** Diffusion / Transformer-Based Synthesis slot: FILM, run at the exact time step. */
    FILM(ModeFamily.AI, experimental = true, model = AiModel.FILM),
    ;

    companion object {
        val DEFAULT = BLOCK_MATCHING
    }
}
