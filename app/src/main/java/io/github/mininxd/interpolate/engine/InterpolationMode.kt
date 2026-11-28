package io.github.mininxd.interpolate.engine

import io.github.mininxd.interpolate.engine.ai.AiModel

/** How a mode synthesizes in-between frames. */
enum class ModeFamily { CLASSIC, AI }

/**
 * Every interpolation mode the app offers.
 *
 * [experimental] is set for anything that is approximate in a way users should know about:
 * heuristics that can produce visible artifacts, or AI modes whose output is only partly
 * produced by the network (see each mode's description string).
 */
enum class InterpolationMode(
    val family: ModeFamily,
    val experimental: Boolean,
    val model: AiModel? = null,
) {
    /** Repeats the nearest source frame. No new image content, just a constant frame rate. */
    DUPLICATE(ModeFamily.CLASSIC, experimental = false),

    /** Cross-fades neighbouring frames. */
    BLEND(ModeFamily.CLASSIC, experimental = false),

    /** Block-matching motion compensation on a 1/8 luma copy (the default). */
    MOTION(ModeFamily.CLASSIC, experimental = false),

    /** Two-level block matching (1/8 then 1/4), bidirectional vectors and occlusion voting. */
    MOTION_HQ(ModeFamily.CLASSIC, experimental = true),

    /** Dense pyramidal Lucas-Kanade optical flow on the GPU. */
    OPTICAL_FLOW(ModeFamily.CLASSIC, experimental = true),

    /** RIFE 4.25 Lite once per source pair (t = 0.5); other phases fade toward that frame. */
    RIFE_FAST(ModeFamily.AI, experimental = true, model = AiModel.RIFE),

    /** RIFE 4.25 Lite applied recursively to reach the requested phase (1/8 step grid). */
    RIFE(ModeFamily.AI, experimental = true, model = AiModel.RIFE),

    /** FILM, which accepts an arbitrary time step, run once per output frame. */
    FILM(ModeFamily.AI, experimental = true, model = AiModel.FILM),
    ;

    companion object {
        val DEFAULT = MOTION
    }
}
