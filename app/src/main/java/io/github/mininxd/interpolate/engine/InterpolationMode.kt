package io.github.mininxd.interpolate.engine

import io.github.mininxd.interpolate.engine.ai.AiModel

/** Where a mode runs: OpenGL ES shaders only, or a neural network through LiteRT. */
enum class ModeFamily { CLASSIC, AI }

/**
 * The eleven interpolation modes.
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

    /**
     * Motion-Adaptive Interpolation (simplified): per pixel, the local frame difference and the
     * block-matching vector magnitude choose between a cross-fade (static), the motion-compensated
     * blend (moving, warp agrees) and the nearer warped frame (moving, warp disagrees).
     */
    MOTION_ADAPTIVE(ModeFamily.CLASSIC, experimental = true),

    /**
     * Block Matching with OBMC (simplified): the Block Matching motion field, composited by
     * warping with the four neighbouring block-centre vectors and blending them with
     * raised-cosine window weights, which reduces blocking artefacts.
     */
    BLOCK_MATCHING_OBMC(ModeFamily.CLASSIC, experimental = true),

    /**
     * Motion-Compensated Median (simplified): per-channel median of the forward warp, the
     * backward warp and the plain cross-fade, which discards one-sided warp outliers.
     */
    MC_MEDIAN(ModeFamily.CLASSIC, experimental = true),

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
