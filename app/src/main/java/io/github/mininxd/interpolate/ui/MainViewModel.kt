package io.github.mininxd.interpolate.ui

import android.app.Application
import android.content.Intent
import android.graphics.Bitmap
import android.media.MediaFormat
import android.net.Uri
import androidx.core.net.toUri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.WorkInfo
import androidx.work.WorkManager
import io.github.mininxd.interpolate.engine.InterpolationMode
import io.github.mininxd.interpolate.engine.InterpolationOptions
import io.github.mininxd.interpolate.engine.OutputCodec
import io.github.mininxd.interpolate.engine.VideoInfo
import io.github.mininxd.interpolate.engine.VideoInterpolator
import io.github.mininxd.interpolate.engine.VideoProbe
import io.github.mininxd.interpolate.work.InterpolateWorker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface JobState {
    data object Idle : JobState
    data object Queued : JobState
    data class Running(val progress: Float, val renderFps: Float, val etaSeconds: Long) : JobState
    data class Done(val output: Uri, val width: Int, val height: Int, val audioSkipped: Boolean) : JobState
    data class Failed(val message: String) : JobState
    data object Cancelled : JobState
}

data class UiState(
    val video: VideoInfo? = null,
    val thumbnail: Bitmap? = null,
    val loading: Boolean = false,
    val probeError: String? = null,
    val mode: InterpolationMode = InterpolationMode.MOTION,
    val codec: OutputCodec = OutputCodec.AVC,
    val hevcAvailable: Boolean = false,
)

class MainViewModel(app: Application) : AndroidViewModel(app) {
    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui.asStateFlow()

    /** Set after the user dismisses a finished/failed job so the card disappears. */
    private val dismissedJob = MutableStateFlow<java.util.UUID?>(null)

    private var lastJobId: java.util.UUID? = null

    val job: StateFlow<JobState> = combine(
        WorkManager.getInstance(app).getWorkInfosForUniqueWorkFlow(InterpolateWorker.UNIQUE_NAME),
        dismissedJob,
    ) { infos, dismissed ->
        val info = infos.lastOrNull()
        lastJobId = info?.id
        if (info == null || info.id == dismissed) JobState.Idle else info.toJobState()
    }.stateIn(viewModelScope, SharingStarted.Eagerly, JobState.Idle)

    init {
        viewModelScope.launch(Dispatchers.Default) {
            val hevc = VideoInterpolator.hasEncoder(MediaFormat.MIMETYPE_VIDEO_HEVC)
            _ui.update { it.copy(hevcAvailable = hevc) }
        }
    }

    fun select(uri: Uri) {
        val ctx = getApplication<Application>()
        runCatching { ctx.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        dismiss()
        _ui.update { it.copy(loading = true, probeError = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { VideoProbe.probe(ctx, uri) to VideoProbe.thumbnail(ctx, uri) }
            }
            result.onSuccess { (info, thumb) ->
                _ui.update { it.copy(video = info, thumbnail = thumb, loading = false) }
            }.onFailure { e ->
                _ui.update { it.copy(loading = false, probeError = e.message ?: "Unsupported file") }
            }
        }
    }

    fun setMode(mode: InterpolationMode) = _ui.update { it.copy(mode = mode) }
    fun setCodec(codec: OutputCodec) = _ui.update { it.copy(codec = codec) }

    fun start() {
        val state = _ui.value
        val video = state.video ?: return
        dismissedJob.value = null
        InterpolateWorker.enqueue(
            getApplication(),
            video.uri,
            video.name,
            InterpolationOptions(mode = state.mode, codec = state.codec),
        )
    }

    fun cancel() = InterpolateWorker.cancel(getApplication())

    /** Hides a finished / failed / cancelled job card. */
    fun dismiss() {
        val id = lastJobId ?: return
        val current = job.value
        if (current is JobState.Done || current is JobState.Failed || current is JobState.Cancelled) {
            dismissedJob.value = id
        }
    }

    fun reset() {
        dismiss()
        _ui.update { it.copy(video = null, thumbnail = null, probeError = null) }
    }
}

private fun WorkInfo.toJobState(): JobState = when (state) {
    WorkInfo.State.ENQUEUED, WorkInfo.State.BLOCKED -> JobState.Queued
    WorkInfo.State.RUNNING -> {
        val p = progress.getFloat(InterpolateWorker.KEY_PROGRESS, -1f)
        if (p < 0f) JobState.Queued
        else JobState.Running(
            progress = p,
            renderFps = progress.getFloat(InterpolateWorker.KEY_RENDER_FPS, 0f),
            etaSeconds = progress.getLong(InterpolateWorker.KEY_ETA, -1),
        )
    }
    WorkInfo.State.SUCCEEDED -> outputData.getString(InterpolateWorker.KEY_OUTPUT)?.let {
        JobState.Done(
            output = it.toUri(),
            width = outputData.getInt(InterpolateWorker.KEY_OUT_WIDTH, 0),
            height = outputData.getInt(InterpolateWorker.KEY_OUT_HEIGHT, 0),
            audioSkipped = outputData.getBoolean(InterpolateWorker.KEY_AUDIO_SKIPPED, false),
        )
    } ?: JobState.Failed("No output")
    WorkInfo.State.FAILED -> JobState.Failed(outputData.getString(InterpolateWorker.KEY_ERROR) ?: "Unknown error")
    WorkInfo.State.CANCELLED -> JobState.Cancelled
}
