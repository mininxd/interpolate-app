package io.github.mininxd.interpolate.work

import android.app.Notification
import android.content.Context
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.net.toUri
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import io.github.mininxd.interpolate.InterpolateApp
import io.github.mininxd.interpolate.R
import io.github.mininxd.interpolate.engine.InterpolationMode
import io.github.mininxd.interpolate.engine.InterpolationOptions
import io.github.mininxd.interpolate.engine.OutputCodec
import io.github.mininxd.interpolate.engine.StabilizeMethod
import io.github.mininxd.interpolate.engine.StabilizeSmooth
import io.github.mininxd.interpolate.engine.TargetFps
import io.github.mininxd.interpolate.engine.OutputStore
import io.github.mininxd.interpolate.engine.Stage
import io.github.mininxd.interpolate.engine.VideoInterpolator
import io.github.mininxd.interpolate.engine.ai.UpscaleFactor
import io.github.mininxd.interpolate.engine.ai.UpscaleModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.cancellation.CancellationException

class InterpolateWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {

    private var lastNotify = 0L
    /** Frame rate shown in the notification (the source rate when only upscaling). */
    private var targetFps = inputData.getInt(KEY_DISPLAY_FPS, inputData.getInt(KEY_TARGET_FPS, TargetFps.DEFAULT))
    private val upscaleOnly = inputData.getInt(KEY_TARGET_FPS, TargetFps.DEFAULT) == TargetFps.ORIGINAL
    /** Original frame rate, no upscale, stabilization on: a stabilization-only job. */
    private val stabilizeOnly = upscaleOnly &&
        inputData.getString(KEY_UPSCALE) == UpscaleFactor.OFF.name &&
        runCatching { StabilizeMethod.valueOf(inputData.getString(KEY_STABILIZE)!!) }.getOrDefault(StabilizeMethod.OFF).isOn
    private var stage = Stage.PROCESSING
    private var backendLabel: String? = null

    override suspend fun getForegroundInfo(): ForegroundInfo = foregroundInfo(0, indeterminate = true)

    override suspend fun doWork(): Result {
        val uri = inputData.getString(KEY_INPUT)?.toUri() ?: return Result.failure(workDataOf(KEY_ERROR to "Missing input"))
        val name = inputData.getString(KEY_NAME) ?: "video.mp4"
        val options = InterpolationOptions(
            mode = runCatching { InterpolationMode.valueOf(inputData.getString(KEY_MODE)!!) }.getOrDefault(InterpolationMode.DEFAULT),
            codec = runCatching { OutputCodec.valueOf(inputData.getString(KEY_CODEC)!!) }.getOrDefault(OutputCodec.AVC),
            targetFps = inputData.getInt(KEY_TARGET_FPS, TargetFps.DEFAULT),
            highQuality = inputData.getBoolean(KEY_HIGH_QUALITY, false),
            upscale = runCatching { UpscaleFactor.valueOf(inputData.getString(KEY_UPSCALE)!!) }.getOrDefault(UpscaleFactor.OFF),
            upscaleModel = runCatching { UpscaleModel.valueOf(inputData.getString(KEY_UPSCALE_MODEL)!!) }
                .getOrDefault(UpscaleModel.DEFAULT),
            faceEnhance = inputData.getBoolean(KEY_FACE_ENHANCE, false),
            stabilize = runCatching { StabilizeMethod.valueOf(inputData.getString(KEY_STABILIZE)!!) }
                .getOrDefault(StabilizeMethod.OFF),
            stabilizeSmooth = runCatching { StabilizeSmooth.valueOf(inputData.getString(KEY_STAB_SMOOTH)!!) }
                .getOrDefault(StabilizeSmooth.DEFAULT),
        )

        runCatching { setForeground(foregroundInfo(0, indeterminate = true)) }

        val tmp = File(applicationContext.cacheDir, "interpolate-$id.mp4")
        return try {
            val result = withContext(Dispatchers.Default) {
                VideoInterpolator(
                    context = applicationContext,
                    input = uri,
                    output = tmp,
                    options = options,
                    onProgress = { p ->
                        setProgressAsync(
                            workDataOf(
                                KEY_PROGRESS to p.fraction,
                                KEY_RENDER_FPS to p.renderFps,
                                KEY_ETA to p.etaSeconds,
                                KEY_FRAMES to p.framesWritten,
                                KEY_STAGE to p.stage.name,
                                KEY_BACKEND to p.backend?.label,
                                KEY_UPSCALE_BACKEND to p.upscaleBackend?.label,
                                KEY_FACE_BACKEND to p.faceBackend?.label,
                                KEY_STAB_BACKEND to p.stabBackend?.label,
                                KEY_MODEL_NAME to p.modelName,
                            ),
                        )
                        val now = System.currentTimeMillis()
                        val label = (if (p.stage == Stage.PREPARING_MODEL) p.upscaleBackend ?: p.backend else p.backend ?: p.upscaleBackend)?.label
                        val changed = p.stage != stage || label != backendLabel
                        stage = p.stage
                        backendLabel = label
                        if (changed || now - lastNotify > 1000) {
                            lastNotify = now
                            setForegroundAsync(foregroundInfo((p.fraction * 100).toInt(), indeterminate = false))
                        }
                    },
                    isCancelled = { isStopped },
                ).run()
            }
            val outUri: Uri = OutputStore.publish(applicationContext, tmp, OutputStore.outputName(name, result.targetFps))
            Result.success(
                workDataOf(
                    KEY_OUTPUT to outUri.toString(),
                    KEY_OUT_WIDTH to result.width,
                    KEY_OUT_HEIGHT to result.height,
                    KEY_SRC_WIDTH to result.requestedWidth,
                    KEY_SRC_HEIGHT to result.requestedHeight,
                    KEY_TARGET_FPS to result.targetFps,
                    KEY_FRAMES to result.frames,
                    KEY_AUDIO_SKIPPED to (result.hadAudio && !result.audioCopied),
                    KEY_MODE to (if (upscaleOnly) null else options.mode.name),
                    KEY_BACKEND to result.backend?.label,
                    KEY_UPSCALE to options.upscale.name,
                    KEY_UPSCALE_MODEL to options.upscaleModel.name,
                    KEY_UPSCALE_BACKEND to result.upscaleBackend?.label,
                    KEY_FACE_ENHANCE to options.faceEnhance,
                    KEY_FACE_BACKEND to result.faceBackend?.label,
                    KEY_STABILIZE to options.stabilize.name,
                    KEY_STAB_BACKEND to result.stabBackend?.label,
                ),
            )
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            if (isStopped) throw CancellationException("Stopped")
            Result.failure(workDataOf(KEY_ERROR to (t.message ?: t.javaClass.simpleName)))
        } finally {
            tmp.delete()
        }
    }

    private fun foregroundInfo(percent: Int, indeterminate: Boolean): ForegroundInfo {
        val cancel = WorkManager.getInstance(applicationContext).createCancelPendingIntent(id)
        val notification: Notification = NotificationCompat.Builder(applicationContext, InterpolateApp.CHANNEL_PROGRESS)
            .setSmallIcon(R.drawable.ic_launcher_monochrome)
            .setContentTitle(
                when {
                    stabilizeOnly -> applicationContext.getString(R.string.notif_title_stabilize)
                    upscaleOnly -> applicationContext.getString(R.string.notif_title_upscale)
                    else -> applicationContext.getString(R.string.notif_title, targetFps)
                },
            )
            .setContentText(
                when {
                    indeterminate -> applicationContext.getString(R.string.queued)
                    stage == Stage.DOWNLOADING_MODEL -> applicationContext.getString(R.string.notif_downloading, percent)
                    stage == Stage.PREPARING_MODEL -> applicationContext.getString(R.string.preparing_backend, backendLabel ?: "")
                    stage == Stage.ANALYZING -> applicationContext.getString(R.string.analyzing_title)
                    backendLabel != null -> applicationContext.getString(R.string.notif_progress_ai, percent, targetFps, backendLabel)
                    else -> applicationContext.getString(R.string.notif_progress, percent, targetFps)
                },
            )
            .setProgress(100, percent, indeterminate || stage == Stage.PREPARING_MODEL)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_PROGRESS)
            .addAction(0, applicationContext.getString(R.string.cancel), cancel)
            .build()
        val type = if (Build.VERSION.SDK_INT >= 35) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
        } else {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        }
        return ForegroundInfo(NOTIFICATION_ID, notification, type)
    }

    companion object {
        const val UNIQUE_NAME = "interpolate"
        const val KEY_INPUT = "input"
        const val KEY_NAME = "name"
        const val KEY_MODE = "mode"
        const val KEY_CODEC = "codec"
        const val KEY_TARGET_FPS = "target_fps"
        const val KEY_HIGH_QUALITY = "high_quality"
        const val KEY_DISPLAY_FPS = "display_fps"
        const val KEY_UPSCALE = "upscale"
        const val KEY_UPSCALE_MODEL = "upscale_model"
        const val KEY_UPSCALE_BACKEND = "upscale_backend"
        const val KEY_FACE_ENHANCE = "face_enhance"
        const val KEY_FACE_BACKEND = "face_backend"
        const val KEY_STABILIZE = "stabilize"
        const val KEY_STAB_SMOOTH = "stab_smooth"
        const val KEY_STAB_BACKEND = "stab_backend"
        const val KEY_MODEL_NAME = "model_name"
        const val KEY_PROGRESS = "progress"
        const val KEY_RENDER_FPS = "render_fps"
        const val KEY_ETA = "eta"
        const val KEY_FRAMES = "frames"
        const val KEY_OUTPUT = "output"
        const val KEY_OUT_WIDTH = "out_w"
        const val KEY_OUT_HEIGHT = "out_h"
        const val KEY_SRC_WIDTH = "src_w"
        const val KEY_SRC_HEIGHT = "src_h"
        const val KEY_AUDIO_SKIPPED = "audio_skipped"
        const val KEY_ERROR = "error"
        const val KEY_STAGE = "stage"
        const val KEY_BACKEND = "backend"
        private const val NOTIFICATION_ID = 6060

        fun enqueue(context: Context, input: Uri, name: String, options: InterpolationOptions, displayFps: Int) {
            val request = OneTimeWorkRequestBuilder<InterpolateWorker>()
                .setInputData(
                    workDataOf(
                        KEY_INPUT to input.toString(),
                        KEY_NAME to name,
                        KEY_MODE to options.mode.name,
                        KEY_CODEC to options.codec.name,
                        KEY_TARGET_FPS to options.targetFps,
                        KEY_HIGH_QUALITY to options.highQuality,
                        KEY_UPSCALE to options.upscale.name,
                        KEY_UPSCALE_MODEL to options.upscaleModel.name,
                        KEY_FACE_ENHANCE to options.faceEnhance,
                        KEY_STABILIZE to options.stabilize.name,
                        KEY_STAB_SMOOTH to options.stabilizeSmooth.name,
                        KEY_DISPLAY_FPS to displayFps,
                    ),
                )
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(UNIQUE_NAME, ExistingWorkPolicy.REPLACE, request)
        }

        fun cancel(context: Context) {
            WorkManager.getInstance(context).cancelUniqueWork(UNIQUE_NAME)
        }
    }
}
