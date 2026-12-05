package io.github.mininxd.interpolate.engine

import android.content.Context
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import io.github.mininxd.interpolate.engine.ai.AiBackend
import io.github.mininxd.interpolate.engine.ai.AiFaceEnhancer
import io.github.mininxd.interpolate.engine.ai.AiFlowEstimator
import io.github.mininxd.interpolate.engine.ai.AiInterpolator
import io.github.mininxd.interpolate.engine.ai.AiUpscaler
import io.github.mininxd.interpolate.engine.ai.FaceModel
import io.github.mininxd.interpolate.engine.ai.ModelFile
import io.github.mininxd.interpolate.engine.ai.ModelStore
import io.github.mininxd.interpolate.engine.ai.StabModel
import io.github.mininxd.interpolate.engine.ai.UpscaleFactor
import io.github.mininxd.interpolate.engine.ai.UpscaleModel
import java.io.File
import java.nio.ByteBuffer
import kotlin.coroutines.cancellation.CancellationException
import kotlin.math.roundToInt
import kotlin.math.roundToLong

enum class OutputCodec(val mime: String) {
    AVC(MediaFormat.MIMETYPE_VIDEO_AVC),
    HEVC(MediaFormat.MIMETYPE_VIDEO_HEVC),
}

object TargetFps {
    val OPTIONS = listOf(60, 90, 120)
    const val DEFAULT = 60
    /** Keep the source frame rate: no interpolation, only upscaling. */
    const val ORIGINAL = 0

    /** Frame rate the encoder will run at for [target] and a source of [sourceFps]. */
    fun effective(target: Int, sourceFps: Float?): Int =
        if (target == ORIGINAL) (sourceFps ?: 30f).roundToInt().coerceIn(1, 240) else target
}

data class EncoderPlan(val mime: String, val width: Int, val height: Int)

/**
 * An encoder that can take the job, the output size it will use, and the frame rate to write
 * into its format. [configFps] can be lower than the target frame rate: frame timing comes
 * from the per-frame presentation timestamps, not from KEY_FRAME_RATE, so the output keeps
 * both its resolution and its frame rate — the encoder just works through the frames slower.
 */
internal data class EncoderChoice(val name: String, val width: Int, val height: Int, val configFps: Int)

data class InterpolationOptions(
    val mode: InterpolationMode = InterpolationMode.DEFAULT,
    val codec: OutputCodec = OutputCodec.AVC,
    val targetFps: Int = TargetFps.DEFAULT,
    /** Block Matching: add the bidirectional 1/4 refinement. RIFE: recursive instead of one run per pair. */
    val highQuality: Boolean = false,
    /** Real-ESRGAN pass on every output frame, after interpolation. */
    val upscale: UpscaleFactor = UpscaleFactor.OFF,
    val upscaleModel: UpscaleModel = UpscaleModel.DEFAULT,
    /** GFPGAN face enhancement pass on every output frame, after interpolation (Experimental). */
    val faceEnhance: Boolean = false,
    /** Video stabilization: a motion-analysis pass first, then a per-frame warp at ingest (Experimental). */
    val stabilize: StabilizeMethod = StabilizeMethod.OFF,
    /** Path-smoothing window for stabilization (ignored when [stabilize] is Off). */
    val stabilizeSmooth: StabilizeSmooth = StabilizeSmooth.DEFAULT,
)

/** What the pipeline is doing right now. */
enum class Stage { DOWNLOADING_MODEL, PREPARING_MODEL, ANALYZING, PROCESSING }

data class InterpolationProgress(
    val fraction: Float,
    val framesWritten: Int,
    val renderFps: Float,
    val etaSeconds: Long,
    val stage: Stage = Stage.PROCESSING,
    /** Accelerator in use (or being tried while [stage] is PREPARING_MODEL); null for GPU shader modes. */
    val backend: AiBackend? = null,
    /** Model being downloaded or loaded while [stage] is not PROCESSING. */
    val modelName: String? = null,
    /** Accelerator running the upscaler, when upscaling. */
    val upscaleBackend: AiBackend? = null,
    /** Accelerator running the face enhancer, when face enhancement is on. */
    val faceBackend: AiBackend? = null,
    /** Accelerator running the stabilization flow network, when AI stabilization is on. */
    val stabBackend: AiBackend? = null,
)

data class InterpolationResult(
    val width: Int,
    val height: Int,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val targetFps: Int,
    val frames: Int,
    val durationUs: Long,
    val audioCopied: Boolean,
    val hadAudio: Boolean,
    val backend: AiBackend? = null,
    val upscaleBackend: AiBackend? = null,
    val faceBackend: AiBackend? = null,
    val stabBackend: AiBackend? = null,
    /** Size asked for: the source size times the upscale factor. */
    val requestedWidth: Int = sourceWidth,
    val requestedHeight: Int = sourceHeight,
) {
    /** True when no encoder supports the requested size at all and the frame had to shrink. */
    val downscaled: Boolean
        get() = width < requestedWidth * 0.95 || height < requestedHeight * 0.95
}

/**
 * Hardware interpolation pipeline:
 *
 * MediaExtractor -> MediaCodec decoder -> SurfaceTexture (OES) -> GLES2 shaders -> MediaCodec
 * encoder input Surface -> MediaMuxer, with the original audio track copied sample-by-sample.
 * AI modes additionally read each frame back at network resolution and run the model through
 * LiteRT (NPU, then GPU, then CPU).
 *
 * With stabilization on, a separate analysis pass runs first (see [StabilizationAnalyzer]): the
 * input is decoded again, the camera path is estimated and smoothed, and every frame is then
 * warped by its correction at ingest time, before any of the passes above see it.
 *
 * Output timestamps are a constant `1/targetFps` grid laid over the source presentation times,
 * so variable-frame-rate input comes out as constant frame rate.
 */
class VideoInterpolator(
    private val context: Context,
    private val input: Uri,
    private val output: File,
    private val options: InterpolationOptions,
    private val onProgress: (InterpolationProgress) -> Unit,
    private val isCancelled: () -> Boolean,
) {
    fun run(): InterpolationResult {
        val extractor = MediaExtractor()
        var audioExtractor: MediaExtractor? = null
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var encoderSurface: Surface? = null
        var egl: EglCore? = null
        var renderer: FrameRenderer? = null
        var surfaceTexture: SurfaceTexture? = null
        var decoderSurface: Surface? = null
        var muxer: MediaMuxer? = null
        var ai: AiInterpolator? = null
        var upNet: AiUpscaler? = null
        var upscaler: Upscaler? = null
        var faceNet: AiFaceEnhancer? = null
        var faceEnhancer: FaceEnhancer? = null
        var flowNet: AiFlowEstimator? = null
        val callbackThread = HandlerThread("interpolate-frames").apply { start() }
        var success = false
        try {
            extractor.setDataSource(context, input, null)
            val videoTrack = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
            } ?: throw IllegalArgumentException("No video track found")
            extractor.selectTrack(videoTrack)
            val inFormat = extractor.getTrackFormat(videoTrack)
            val inMime = inFormat.getString(MediaFormat.KEY_MIME)!!
            val srcW = inFormat.getInteger(MediaFormat.KEY_WIDTH)
            val srcH = inFormat.getInteger(MediaFormat.KEY_HEIGHT)
            val rotation = if (inFormat.containsKey(MediaFormat.KEY_ROTATION)) inFormat.getInteger(MediaFormat.KEY_ROTATION) else 0
            val durationUs = if (inFormat.containsKey(MediaFormat.KEY_DURATION)) inFormat.getLong(MediaFormat.KEY_DURATION) else 0L
            val keepTiming = options.targetFps == TargetFps.ORIGINAL
            val sourceFps = runCatching { inFormat.getNumber(MediaFormat.KEY_FRAME_RATE)?.toFloat() }.getOrNull()
                ?.takeIf { it > 0f }
                ?: VideoProbe.frameRateFromCount(context, input, durationUs)
            val fps = TargetFps.effective(options.targetFps, sourceFps)
            // Without interpolation the frames are passed through, so no motion or AI work is needed.
            val mode = if (keepTiming) InterpolationMode.DUPLICATE else options.mode
            val upscale = options.upscale
            if (keepTiming && upscale == UpscaleFactor.OFF && !options.stabilize.isOn) {
                throw IllegalArgumentException("Pick a frame rate, an upscale factor or stabilization")
            }
            val reqW = srcW * upscale.factor
            val reqH = srcH * upscale.factor

            // ---- Audio (passthrough) ----
            var audioFormat: MediaFormat? = null
            run {
                val probe = MediaExtractor()
                probe.setDataSource(context, input, null)
                val audioTrack = (0 until probe.trackCount).firstOrNull {
                    probe.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
                }
                if (audioTrack != null) {
                    probe.selectTrack(audioTrack)
                    audioFormat = probe.getTrackFormat(audioTrack)
                    audioExtractor = probe
                } else {
                    probe.release()
                }
            }

            // ---- AI model (download once, then pick an accelerator) ----
            val model = mode.model
            val upModel = options.upscaleModel.takeIf { upscale != UpscaleFactor.OFF }
            val faceModel = FaceModel.DEFAULT.takeIf { options.faceEnhance }
            val stabModel = StabModel.DEFAULT.takeIf { options.stabilize.usesAiFlow }
            checkMemory(listOfNotNull(model, upModel, faceModel, stabModel))
            if (model != null) {
                val file = ModelStore.ensure(
                    context, model,
                    onProgress = { f -> onProgress(InterpolationProgress(f, 0, 0f, -1, Stage.DOWNLOADING_MODEL, modelName = model.displayName)) },
                    isCancelled = isCancelled,
                )
                if (isCancelled()) throw CancellationException("Cancelled")
                ai = AiInterpolator.create(context, model, file) { backend ->
                    onProgress(InterpolationProgress(0f, 0, 0f, -1, Stage.PREPARING_MODEL, backend, model.displayName))
                }
            }
            val backend = ai?.backend
            if (upModel != null) {
                val file = ModelStore.ensure(
                    context, upModel,
                    onProgress = { f -> onProgress(InterpolationProgress(f, 0, 0f, -1, Stage.DOWNLOADING_MODEL, backend, upModel.displayName)) },
                    isCancelled = isCancelled,
                )
                if (isCancelled()) throw CancellationException("Cancelled")
                upNet = AiUpscaler.create(context, upModel, file) { b ->
                    onProgress(InterpolationProgress(0f, 0, 0f, -1, Stage.PREPARING_MODEL, backend, upModel.displayName, b))
                }
            }
            val upscaleBackend = upNet?.backend
            if (faceModel != null) {
                val file = ModelStore.ensure(
                    context, faceModel,
                    onProgress = { f -> onProgress(InterpolationProgress(f, 0, 0f, -1, Stage.DOWNLOADING_MODEL, backend, faceModel.displayName, upscaleBackend)) },
                    isCancelled = isCancelled,
                )
                if (isCancelled()) throw CancellationException("Cancelled")
                faceNet = AiFaceEnhancer.create(context, faceModel, file) { b ->
                    onProgress(InterpolationProgress(0f, 0, 0f, -1, Stage.PREPARING_MODEL, backend, faceModel.displayName, upscaleBackend, faceBackend = b))
                }
            }
            val faceBackend = faceNet?.backend
            if (stabModel != null) {
                val file = ModelStore.ensure(
                    context, stabModel,
                    onProgress = { f -> onProgress(InterpolationProgress(f, 0, 0f, -1, Stage.DOWNLOADING_MODEL, backend, stabModel.displayName, upscaleBackend, faceBackend)) },
                    isCancelled = isCancelled,
                )
                if (isCancelled()) throw CancellationException("Cancelled")
                flowNet = AiFlowEstimator.create(context, stabModel, file) { b ->
                    onProgress(InterpolationProgress(0f, 0, 0f, -1, Stage.PREPARING_MODEL, backend, stabModel.displayName, upscaleBackend, faceBackend, stabBackend = b))
                }
            }
            val stabBackend = flowNet?.backend

            // ---- Stabilization analysis (pass 1: decode again, smooth the camera path) ----
            val warps: List<StabWarp>? = if (options.stabilize.isOn) {
                StabilizationAnalyzer(context, input, options.stabilize, flowNet, { f ->
                    onProgress(
                        InterpolationProgress(
                            ANALYSIS_FRACTION * f, 0, 0f, -1, Stage.ANALYZING, backend,
                            modelName = stabModel?.displayName,
                            upscaleBackend = upscaleBackend, faceBackend = faceBackend, stabBackend = stabBackend,
                        ),
                    )
                }, isCancelled, options.stabilizeSmooth).analyze(sourceFps ?: 30f)
            } else {
                null
            }

            // ---- Encoder ----
            val picked = pickEncoder(options.codec.mime, reqW, reqH, fps)
                ?.let { options.codec.mime to it }
                ?: pickEncoder(MediaFormat.MIMETYPE_VIDEO_AVC, reqW, reqH, fps)
                    ?.let { MediaFormat.MIMETYPE_VIDEO_AVC to it }
                ?: throw IllegalStateException("No encoder can handle this resolution")
            val outMime = picked.first
            val choice = picked.second
            val encoderName = choice.name
            val outW = choice.width
            val outH = choice.height
            val enc = MediaCodec.createByCodecName(encoderName)
            encoder = enc
            val bitrate = chooseBitrate(enc.codecInfo, outMime, outW, outH, fps)
            val outFormat = MediaFormat.createVideoFormat(outMime, outW, outH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
                // The rate the encoder is configured for can be below the target: the output
                // timestamps are set per frame, so the file still runs at the target rate.
                setInteger(MediaFormat.KEY_FRAME_RATE, choice.configFps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            enc.configure(outFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val inputSurface = enc.createInputSurface()
            encoderSurface = inputSurface
            enc.start()

            // ---- GL ----
            val eglCore = EglCore(inputSurface)
            egl = eglCore
            val up = upNet?.let { Upscaler(srcW, srcH, outW, outH, it, upscale.factor) }
            upscaler = up
            val face = faceNet?.let { FaceEnhancer(srcW, srcH, it) }
            faceEnhancer = face
            // With upscaling or face enhancement, frames are composed at source size into an
            // offscreen buffer first (face enhancement first in the chain, then upscaling).
            val gl = if (up != null || face != null) {
                FrameRenderer(srcW, srcH, srcW, srcH, mode, options.highQuality, ai?.width ?: 0, ai?.height ?: 0, stabilize = warps != null)
                    .also { it.outputFbo = face?.base?.fbo ?: up!!.base.fbo }
            } else {
                FrameRenderer(srcW, srcH, outW, outH, mode, options.highQuality, ai?.width ?: 0, ai?.height ?: 0, stabilize = warps != null)
            }
            renderer = gl
            val driver = ai?.let { AiDriver(mode, options.highQuality, it, gl) }
            var srcFrameIndex = 0
            fun ingest(matrix: FloatArray) {
                // The analysis pass counted the same accepted frames in the same order.
                if (warps != null) gl.setStabWarp(warps[minOf(srcFrameIndex, warps.lastIndex)])
                gl.ingest(matrix)
                driver?.push(gl.readAiInput())
                srcFrameIndex++
            }
            val waiter = FrameWaiter()
            val st = SurfaceTexture(gl.oesTexture)
            surfaceTexture = st
            st.setDefaultBufferSize(srcW, srcH)
            st.setOnFrameAvailableListener(waiter, Handler(callbackThread.looper))
            decoderSurface = Surface(st)

            // ---- Decoder (rotation is applied by the muxer's orientation hint, not the decoder) ----
            inFormat.setInteger(MediaFormat.KEY_ROTATION, 0)
            val dec = MediaCodec.createDecoderByType(inMime)
            decoder = dec
            dec.configure(inFormat, decoderSurface, null, 0)
            dec.start()

            // ---- Muxer ----
            val mux = MediaMuxer(output.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = mux
            if (rotation != 0) mux.setOrientationHint(rotation)

            val state = MuxState(mux, audioExtractor, audioFormat)
            val frameIntervalUs = 1_000_000.0 / fps
            val texMatrix = FloatArray(16)
            val info = MediaCodec.BufferInfo()
            val startClock = SystemClock.elapsedRealtime()
            var lastReport = 0L

            var inputDone = false
            var decodeDone = false
            var havePrev = false
            var firstPts = 0L
            var prevPts = 0L
            var lastDelta = (1_000_000.0 / 30).toLong()
            var outIndex = 0L
            var framesWritten = 0
            var missedFrames = 0

            fun outTime(): Double = firstPts + outIndex * frameIntervalUs

            fun emit(ptsUs: Long) {
                if (face != null && up != null) {
                    face.present(up.base.fbo, srcW, srcH, isCancelled)
                    up.present(isCancelled)
                } else if (face != null) {
                    face.present(0, outW, outH, isCancelled)
                } else {
                    up?.present(isCancelled)
                }
                eglCore.setPresentationTime(ptsUs)
                eglCore.swapBuffers()
                framesWritten++
                state.drainEncoder(enc, endOfStream = false)
                val now = SystemClock.elapsedRealtime()
                if (now - lastReport > 250) {
                    lastReport = now
                    val elapsed = (now - startClock).coerceAtLeast(1) / 1000f
                    val rawFraction = if (durationUs > 0) ((ptsUs - firstPts).toFloat() / durationUs).coerceIn(0f, 1f) else 0f
                    // With stabilization, the analysis pass already reported the first slice.
                    val fraction = if (warps != null) ANALYSIS_FRACTION + (1f - ANALYSIS_FRACTION) * rawFraction else rawFraction
                    val rate = framesWritten / elapsed
                    val totalFrames = durationUs / frameIntervalUs
                    val eta = if (rate > 0 && durationUs > 0) ((totalFrames - framesWritten) / rate).roundToLong().coerceAtLeast(0) else -1
                    onProgress(InterpolationProgress(fraction, framesWritten, rate, eta, Stage.PROCESSING, backend, upscaleBackend = upscaleBackend, faceBackend = faceBackend, stabBackend = stabBackend))
                }
            }

            while (!decodeDone) {
                if (isCancelled()) throw CancellationException("Cancelled")

                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val buf = dec.getInputBuffer(inIdx)!!
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            dec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = dec.dequeueOutputBuffer(info, 10_000)
                if (outIdx >= 0) {
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val render = info.size != 0
                    val pts = info.presentationTimeUs
                    dec.releaseOutputBuffer(outIdx, render)
                    if (render) {
                        if (waiter.await(2_500)) {
                            missedFrames = 0
                            st.updateTexImage()
                            st.getTransformMatrix(texMatrix)
                            if (keepTiming) {
                                // No interpolation: every decoded frame is written at its own time.
                                if (!havePrev || pts > prevPts) {
                                    ingest(texMatrix)
                                    gl.advance()
                                    if (!havePrev) firstPts = pts
                                    if (havePrev) lastDelta = pts - prevPts
                                    havePrev = true
                                    prevPts = pts
                                    gl.renderOutput(0f, usePrevOnly = true)
                                    emit(pts)
                                }
                            } else if (!havePrev) {
                                ingest(texMatrix)
                                gl.advance()
                                havePrev = true
                                firstPts = pts
                                prevPts = pts
                            } else if (pts > prevPts) {
                                ingest(texMatrix)
                                while (outTime() < pts) {
                                    val t = outTime()
                                    if (t >= prevPts) {
                                        if (driver != null && isCancelled()) throw CancellationException("Cancelled")
                                        val phase = ((t - prevPts) / (pts - prevPts)).toFloat()
                                        if (driver != null) driver.render(phase) else gl.renderOutput(phase)
                                        emit(t.roundToLong())
                                    }
                                    outIndex++
                                }
                                lastDelta = pts - prevPts
                                prevPts = pts
                                gl.advance()
                            }
                        } else if (++missedFrames > 8) {
                            throw IllegalStateException("Decoder stopped delivering frames")
                        } else {
                            Log.w(TAG, "Frame wait timed out at $pts")
                        }
                    }
                    if (eos) decodeDone = true
                }
                state.drainEncoder(enc, endOfStream = false)
            }

            if (!havePrev) throw IllegalStateException("The video has no decodable frames")

            // Tail: hold the last source frame for its own duration.
            val endPts = prevPts + lastDelta.coerceAtLeast(1)
            while (!keepTiming && outTime() < endPts) {
                if (isCancelled()) throw CancellationException("Cancelled")
                gl.renderOutput(0f, usePrevOnly = true)
                emit(outTime().roundToLong())
                outIndex++
            }

            enc.signalEndOfInputStream()
            state.drainEncoder(enc, endOfStream = true)
            state.finishAudio()
            mux.stop()
            success = true
            onProgress(InterpolationProgress(1f, framesWritten, 0f, 0))
            return InterpolationResult(
                width = outW,
                height = outH,
                sourceWidth = srcW,
                sourceHeight = srcH,
                targetFps = fps,
                frames = framesWritten,
                durationUs = (endPts - firstPts),
                audioCopied = state.audioTrack >= 0,
                hadAudio = audioFormat != null,
                backend = backend,
                upscaleBackend = upscaleBackend,
                faceBackend = faceBackend,
                stabBackend = stabBackend,
                requestedWidth = reqW,
                requestedHeight = reqH,
            )
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { muxer?.release() }
            runCatching { renderer?.release() }
            runCatching { upscaler?.release() }
            runCatching { faceEnhancer?.release() }
            runCatching { decoderSurface?.release() }
            runCatching { surfaceTexture?.release() }
            runCatching { egl?.release() }
            runCatching { ai?.close() }
            runCatching { upNet?.close() }
            runCatching { faceNet?.close() }
            runCatching { flowNet?.close() }
            runCatching { encoderSurface?.release() }
            runCatching { extractor.release() }
            runCatching { audioExtractor?.release() }
            callbackThread.quitSafely()
            if (!success) output.delete()
        }
    }

    /**
     * Fails early with a clear message when the model clearly will not fit, instead of letting the
     * system kill the process halfway through (which would also make WorkManager retry the job).
     */
    private fun checkMemory(models: List<ModelFile>) {
        if (models.isEmpty()) return
        val am = context.getSystemService(android.app.ActivityManager::class.java) ?: return
        val info = android.app.ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val needed = models.sumOf { it.workingMemoryBytes } + (300L shl 20)
        if (info.availMem < needed) {
            val mb = { b: Long -> (b shr 20).toString() }
            val names = models.joinToString(" + ") { it.displayName }
            throw IllegalStateException(
                "$names needs about ${mb(needed)} MB of free memory, but only ${mb(info.availMem)} MB is " +
                    "available. Close other apps, or pick a smaller model or a GPU shader mode.",
            )
        }
    }

    /**
     * Feeds the network for AI modes and picks the layers to composite for each output phase.
     *
     * - RIFE (standard): one inference per source pair at t = 0.5; other phases cross-fade between
     *   the nearer source frame and that result at network resolution.
     * - RIFE (high quality): recursive bisection on a 1/8 grid (t snapped to the nearest k/8).
     * - FILM: one inference per output frame at the exact phase.
     */
    private class AiDriver(
        private val mode: InterpolationMode,
        private val recursive: Boolean,
        private val ai: AiInterpolator,
        private val gl: FrameRenderer,
    ) {
        private var prev: FloatArray? = null
        private var next: FloatArray? = null
        private val nodes = HashMap<Int, FloatArray>()
        private var uploaded = -1

        fun push(frame: FloatArray) {
            prev = next
            next = frame
            nodes.clear()
            uploaded = -1
        }

        fun render(t: Float) {
            if (prev == null || t <= 0.001f) {
                gl.renderOutput(0f)
                return
            }
            when {
                mode == InterpolationMode.RIFE && !recursive -> {
                    upload(GRID / 2)
                    if (t < 0.5f) gl.renderAi(t, AiLayer.PREV, AiLayer.AI, t * 2f)
                    else gl.renderAi(t, AiLayer.AI, AiLayer.NEXT, t * 2f - 1f)
                }
                mode == InterpolationMode.FILM -> {
                    gl.uploadAi(ai.interpolate(prev!!, next!!, t))
                    uploaded = -1
                    gl.renderAi(t, AiLayer.AI, AiLayer.AI, 0f)
                }
                else -> {
                    val k = (t * GRID).roundToInt()
                    when {
                        k <= 0 -> gl.renderOutput(0f)
                        k >= GRID -> gl.renderOutput(1f)
                        else -> {
                            upload(k)
                            gl.renderAi(k.toFloat() / GRID, AiLayer.AI, AiLayer.AI, 0f)
                        }
                    }
                }
            }
        }

        private fun upload(k: Int) {
            if (uploaded == k) return
            gl.uploadAi(node(k))
            uploaded = k
        }

        /** Frame at k/GRID, built by bisection: node(k) = net(node(k - s), node(k + s)) with s = lowest bit of k. */
        private fun node(k: Int): FloatArray = when {
            k <= 0 -> prev!!
            k >= GRID -> next!!
            else -> nodes[k] ?: run {
                val step = k and -k
                ai.interpolate(node(k - step), node(k + step), 0.5f).also { nodes[k] = it }
            }
        }

        companion object {
            const val GRID = 8
        }
    }

    /** Muxer bookkeeping: starts once the encoder reports its format and interleaves audio. */
    private class MuxState(
        private val muxer: MediaMuxer,
        private val audio: MediaExtractor?,
        private val audioFormat: MediaFormat?,
    ) {
        var videoTrack = -1
        var audioTrack = -1
        private var started = false
        private val info = MediaCodec.BufferInfo()
        private val audioInfo = MediaCodec.BufferInfo()
        private val audioBuffer: ByteBuffer by lazy {
            val max = audioFormat?.takeIf { it.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE) }
                ?.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE) ?: 0
            ByteBuffer.allocateDirect(maxOf(max, 256 * 1024))
        }

        fun drainEncoder(encoder: MediaCodec, endOfStream: Boolean) {
            var idleLoops = 0
            while (true) {
                val idx = encoder.dequeueOutputBuffer(info, if (endOfStream) 10_000 else 0)
                when {
                    idx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (!endOfStream || ++idleLoops > 500) return
                    }
                    idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        check(!started) { "Encoder format changed twice" }
                        videoTrack = muxer.addTrack(encoder.outputFormat)
                        if (audioFormat != null) {
                            audioTrack = try {
                                muxer.addTrack(audioFormat)
                            } catch (e: Exception) {
                                Log.w(TAG, "Audio track not supported by MP4 muxer, skipping", e)
                                -1
                            }
                        }
                        muxer.start()
                        started = true
                    }
                    idx >= 0 -> {
                        idleLoops = 0
                        val buf = encoder.getOutputBuffer(idx)!!
                        if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) info.size = 0
                        if (info.size > 0 && started) {
                            buf.position(info.offset)
                            buf.limit(info.offset + info.size)
                            muxer.writeSampleData(videoTrack, buf, info)
                            pumpAudio(info.presentationTimeUs)
                        }
                        encoder.releaseOutputBuffer(idx, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                    }
                }
            }
        }

        private fun pumpAudio(untilUs: Long) {
            val ex = audio ?: return
            if (audioTrack < 0 || !started) return
            while (true) {
                if (ex.sampleTrackIndex < 0) return // end of stream
                val t = ex.sampleTime
                if (t > untilUs) return
                if (t < 0) {
                    // Encoder priming samples before the edit-list start (e.g. AAC): MP4 muxer
                    // rejects negative timestamps, and they are silent anyway.
                    ex.advance()
                    continue
                }
                audioBuffer.clear()
                val size = ex.readSampleData(audioBuffer, 0)
                if (size < 0) return
                audioInfo.set(
                    0, size, t,
                    if (ex.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0,
                )
                muxer.writeSampleData(audioTrack, audioBuffer, audioInfo)
                ex.advance()
            }
        }

        fun finishAudio() {
            check(started) { "Encoder produced no output" }
            pumpAudio(Long.MAX_VALUE)
        }
    }

    private class FrameWaiter : SurfaceTexture.OnFrameAvailableListener {
        private val lock = Object()
        private var available = false

        override fun onFrameAvailable(surfaceTexture: SurfaceTexture) {
            synchronized(lock) {
                available = true
                lock.notifyAll()
            }
        }

        fun await(timeoutMs: Long): Boolean = synchronized(lock) {
            val deadline = SystemClock.elapsedRealtime() + timeoutMs
            while (!available) {
                val remaining = deadline - SystemClock.elapsedRealtime()
                if (remaining <= 0) return false
                lock.wait(remaining)
            }
            available = false
            true
        }
    }

    companion object {
        private const val TAG = "VideoInterpolator"

        /** Share of the reported progress the stabilization analysis pass occupies. */
        private const val ANALYSIS_FRACTION = 0.25f

        /** Returns true if any encoder exists for [mime]. */
        fun hasEncoder(mime: String): Boolean =
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.any { info ->
                info.isEncoder && info.supportedTypes.any { it.equals(mime, ignoreCase = true) }
            }

        /**
         * Predicts the output size/mime the encoder will actually use at [fps].
         * Falls back to H.264 if the preferred codec cannot handle the request.
         */
        fun planOutput(codec: OutputCodec, width: Int, height: Int, fps: Int, upscale: UpscaleFactor = UpscaleFactor.OFF): EncoderPlan? {
            val width = width * upscale.factor
            val height = height * upscale.factor
            pickEncoder(codec.mime, width, height, fps)?.let { choice ->
                return EncoderPlan(codec.mime, choice.width, choice.height)
            }
            if (codec != OutputCodec.AVC) {
                pickEncoder(MediaFormat.MIMETYPE_VIDEO_AVC, width, height, fps)?.let { choice ->
                    return EncoderPlan(MediaFormat.MIMETYPE_VIDEO_AVC, choice.width, choice.height)
                }
            }
            return null
        }

        /**
         * Finds an encoder (hardware first) for the requested size, keeping the resolution
         * whenever any encoder supports the size at all:
         *
         * 1. an encoder that supports the size at the target frame rate;
         * 2. otherwise an encoder that supports the size at a lower rate — it is configured
         *    with the highest rate it supports for that size, and because frame timing comes
         *    from the per-frame presentation timestamps, the output still has the requested
         *    resolution AND frame rate (encoding simply takes longer);
         * 3. only when the size itself is beyond every encoder, the largest smaller size an
         *    encoder supports at the target rate (the old behaviour).
         */
        internal fun pickEncoder(mime: String, width: Int, height: Int, fps: Int): EncoderChoice? {
            val candidates = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
                .filter { info -> info.isEncoder && info.supportedTypes.any { it.equals(mime, ignoreCase = true) } }
                .sortedBy { if (it.isHardwareAccelerated) 0 else 1 }
                .mapNotNull { info ->
                    runCatching { info.getCapabilitiesForType(mime).videoCapabilities }
                        .getOrNull()?.let { info.name to it }
                }
            fun aligned(caps: MediaCodecInfo.VideoCapabilities, scale: Double): Pair<Int, Int> =
                align((width * scale).roundToInt(), caps.widthAlignment.coerceAtLeast(2)) to
                    align((height * scale).roundToInt(), caps.heightAlignment.coerceAtLeast(2))

            // 1. Full size at the full target rate.
            for ((name, caps) in candidates) {
                val (w, h) = aligned(caps, 1.0)
                if (w >= 64 && h >= 64 && caps.isSizeSupported(w, h) &&
                    runCatching { caps.areSizeAndRateSupported(w, h, fps.toDouble()) }.getOrDefault(false)
                ) {
                    return EncoderChoice(name, w, h, fps)
                }
            }
            // 2. Full size, configured at the highest rate the encoder supports for that size.
            //    Probed with a descending ladder of common rates: the dedicated frame-rate-range
            //    getters differ between SDK stubs, areSizeAndRateSupported does not.
            val ladder = listOf(fps, 120, 90, 60, 50, 48, 30, 25, 24, 20, 15, 10, 5, 2, 1)
                .filter { it in 1 until fps }.distinct().sortedDescending()
            for ((name, caps) in candidates) {
                val (w, h) = aligned(caps, 1.0)
                if (w < 64 || h < 64 || !caps.isSizeSupported(w, h)) continue
                for (cfg in ladder) {
                    if (runCatching { caps.areSizeAndRateSupported(w, h, cfg.toDouble()) }.getOrDefault(false)) {
                        return EncoderChoice(name, w, h, cfg)
                    }
                }
            }
            // 3. Last resort: shrink until some encoder takes the size at the target rate.
            for ((name, caps) in candidates) {
                var scale = 1.0
                repeat(12) {
                    val (w, h) = aligned(caps, scale)
                    if (w >= 64 && h >= 64 && caps.isSizeSupported(w, h) &&
                        runCatching { caps.areSizeAndRateSupported(w, h, fps.toDouble()) }.getOrDefault(false)
                    ) {
                        return EncoderChoice(name, w, h, fps)
                    }
                    scale *= 0.85
                }
            }
            return null
        }

        private fun align(v: Int, a: Int): Int = maxOf(a, v / a * a)

        private fun chooseBitrate(info: MediaCodecInfo, mime: String, w: Int, h: Int, fps: Int): Int {
            val bpp = if (mime == MediaFormat.MIMETYPE_VIDEO_HEVC) 0.07 else 0.11
            val target = (w.toDouble() * h * fps * bpp).toInt()
            val range = runCatching { info.getCapabilitiesForType(mime).videoCapabilities?.bitrateRange }.getOrNull()
            return range?.clamp(target) ?: target
        }
    }
}
