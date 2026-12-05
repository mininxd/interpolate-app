package io.github.mininxd.interpolate.ui

import android.app.Application
import android.content.Context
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
import io.github.mininxd.interpolate.engine.StabilizeMethod
import io.github.mininxd.interpolate.engine.StabilizeSmooth
import io.github.mininxd.interpolate.engine.Stage
import io.github.mininxd.interpolate.engine.TargetFps
import io.github.mininxd.interpolate.engine.ai.AiModel
import io.github.mininxd.interpolate.engine.ai.FaceModel
import io.github.mininxd.interpolate.engine.ai.ModelStore
import io.github.mininxd.interpolate.engine.ai.StabModel
import io.github.mininxd.interpolate.engine.ai.UpscaleFactor
import io.github.mininxd.interpolate.engine.ai.UpscaleModel
import io.github.mininxd.interpolate.engine.VideoInfo
import io.github.mininxd.interpolate.engine.VideoInterpolator
import io.github.mininxd.interpolate.engine.VideoProbe
import io.github.mininxd.interpolate.update.InstallReceiver
import io.github.mininxd.interpolate.update.ReleaseInfo
import io.github.mininxd.interpolate.update.Updater
import io.github.mininxd.interpolate.work.InterpolateWorker
import kotlinx.coroutines.Job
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
    data class Running(
        val progress: Float,
        val renderFps: Float,
        val etaSeconds: Long,
        val stage: Stage = Stage.PROCESSING,
        /** Accelerator label for AI modes ("NPU", "GPU", "GPU + CPU", "CPU"), null for shader modes. */
        val backend: String? = null,
        /** Accelerator running the upscaler, when upscaling. */
        val upscaleBackend: String? = null,
        /** Accelerator running the stabilization flow network, when AI stabilization is on. */
        val stabBackend: String? = null,
        /** Model being downloaded or loaded. */
        val modelName: String? = null,
    ) : JobState
    data class Done(
        val output: Uri,
        val width: Int,
        val height: Int,
        val sourceWidth: Int,
        val sourceHeight: Int,
        val targetFps: Int,
        val audioSkipped: Boolean,
        /** Null when only upscaling (no interpolation). */
        val mode: InterpolationMode?,
        val backend: String?,
        val upscale: UpscaleFactor = UpscaleFactor.OFF,
        val upscaleModel: UpscaleModel? = null,
        val upscaleBackend: String? = null,
        val faceEnhance: Boolean = false,
        val faceBackend: String? = null,
        val stabilize: StabilizeMethod = StabilizeMethod.OFF,
        val stabBackend: String? = null,
    ) : JobState {
        val downscaled: Boolean
            get() = width < sourceWidth * 0.95 || height < sourceHeight * 0.95
    }
    data class Failed(val message: String) : JobState
    data object Cancelled : JobState
}

/** In-app update dialog state. */
sealed interface UpdateState {
    data object Hidden : UpdateState
    data object Checking : UpdateState
    data class UpToDate(val installed: String, val latest: String) : UpdateState
    data class Available(val release: ReleaseInfo, val installed: String) : UpdateState
    data class Downloading(val release: ReleaseInfo, val progress: Float) : UpdateState
    /** Downloaded and verified; Android needs "Install unknown apps" allowed for this app. */
    data class NeedsPermission(val release: ReleaseInfo) : UpdateState
    data class Installing(val release: ReleaseInfo) : UpdateState
    data class Error(val message: String, val release: ReleaseInfo? = null) : UpdateState
}

data class UiState(
    val video: VideoInfo? = null,
    val thumbnail: Bitmap? = null,
    val loading: Boolean = false,
    val probeError: String? = null,
    val mode: InterpolationMode = InterpolationMode.DEFAULT,
    val codec: OutputCodec = OutputCodec.AVC,
    val targetFps: Int = TargetFps.DEFAULT,
    /** Speed/quality switch for modes with [InterpolationMode.hasQualityOption]. */
    val highQuality: Boolean = false,
    val upscale: UpscaleFactor = UpscaleFactor.OFF,
    val upscaleModel: UpscaleModel = UpscaleModel.DEFAULT,
    /** GFPGAN face enhancement on every output frame (Experimental). */
    val faceEnhance: Boolean = false,
    /** Video stabilization method (Experimental). */
    val stabilize: StabilizeMethod = StabilizeMethod.OFF,
    /** Path-smoothing window for stabilization. */
    val stabilizeSmooth: StabilizeSmooth = StabilizeSmooth.DEFAULT,
    val hevcAvailable: Boolean = false,
    /** Models already downloaded to the device. */
    val modelsReady: Set<AiModel> = emptySet(),
    val upscaleModelsReady: Set<UpscaleModel> = emptySet(),
    /** Whether the GFPGAN model is already downloaded to the device. */
    val faceModelReady: Boolean = false,
    /** Whether the SpyNet stabilization model is already downloaded to the device. */
    val stabModelReady: Boolean = false,
    /** Accelerator the upscaler used on its last run on this device. */
    val lastUpscaleBackend: String? = null,
    /** Accelerator the face enhancer used on its last run on this device. */
    val lastFaceBackend: String? = null,
    /** Accelerator the stabilization flow network used on its last run on this device. */
    val lastStabBackend: String? = null,
    /** Accelerator each model used on its last run on this device. */
    val lastBackend: Map<AiModel, String> = emptyMap(),
)

class MainViewModel(app: Application) : AndroidViewModel(app) {
    private val prefs = app.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
    private val _ui = MutableStateFlow(
        UiState(
            mode = prefs.getString(PREF_MODE, null)
                ?.let { runCatching { InterpolationMode.valueOf(it) }.getOrNull() }
                ?: InterpolationMode.DEFAULT,
            highQuality = prefs.getBoolean(PREF_HIGH_QUALITY, false),
            upscale = prefs.getString(PREF_UPSCALE, null)
                ?.let { runCatching { UpscaleFactor.valueOf(it) }.getOrNull() } ?: UpscaleFactor.OFF,
            upscaleModel = prefs.getString(PREF_UPSCALE_MODEL, null)
                ?.let { runCatching { UpscaleModel.valueOf(it) }.getOrNull() } ?: UpscaleModel.DEFAULT,
            faceEnhance = prefs.getBoolean(PREF_FACE_ENHANCE, false),
            stabilize = prefs.getString(PREF_STABILIZE, null)
                ?.let { runCatching { StabilizeMethod.valueOf(it) }.getOrNull() } ?: StabilizeMethod.OFF,
            stabilizeSmooth = prefs.getString(PREF_STAB_SMOOTH, null)
                ?.let { runCatching { StabilizeSmooth.valueOf(it) }.getOrNull() } ?: StabilizeSmooth.DEFAULT,
        ),
    )
    val ui: StateFlow<UiState> = _ui.asStateFlow()

    private val _update = MutableStateFlow<UpdateState>(UpdateState.Hidden)
    val update: StateFlow<UpdateState> = _update.asStateFlow()
    private val _autoUpdate = MutableStateFlow(prefs.getBoolean(PREF_AUTO_UPDATE, true))
    val autoUpdate: StateFlow<Boolean> = _autoUpdate.asStateFlow()
    val installedVersion: String = Updater.installedVersion(app)
    private var updateJob: Job? = null
    private var downloadedApk: java.io.File? = null

    /** Persisted so a finished WorkManager job is not shown again after reset or process restore. */
    private val dismissedJob = MutableStateFlow(
        prefs.getString(PREF_DISMISSED_JOB, null)?.let { runCatching { java.util.UUID.fromString(it) }.getOrNull() },
    )

    private var lastJobId: java.util.UUID? = null

    val job: StateFlow<JobState> = combine(
        WorkManager.getInstance(app).getWorkInfosForUniqueWorkFlow(InterpolateWorker.UNIQUE_NAME),
        dismissedJob,
    ) { infos, dismissed ->
        val info = infos.lastOrNull()
        lastJobId = info?.id
        val state = if (info == null || info.id == dismissed) JobState.Idle else info.toJobState()
        if (state is JobState.Done) onFinished(state)
        state
    }.stateIn(viewModelScope, SharingStarted.Eagerly, JobState.Idle)

    init {
        viewModelScope.launch(Dispatchers.Default) {
            val hevc = VideoInterpolator.hasEncoder(MediaFormat.MIMETYPE_VIDEO_HEVC)
            _ui.update { it.copy(hevcAvailable = hevc) }
        }
        refreshModels()
        val last = prefs.getLong(PREF_LAST_UPDATE_CHECK, 0L)
        if (_autoUpdate.value && System.currentTimeMillis() - last > DAY_MS) checkForUpdates(manual = false)
        viewModelScope.launch {
            InstallReceiver.result.collect { err ->
                val s = _update.value
                if (err != null && s is UpdateState.Installing) _update.value = UpdateState.Error(err, s.release)
            }
        }
    }

    /** [manual] shows every result; the daily automatic check only shows a newer release. */
    fun checkForUpdates(manual: Boolean = true) {
        if (updateJob?.isActive == true) return
        if (manual) _update.value = UpdateState.Checking
        updateJob = viewModelScope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { Updater.fetchLatest() } }
            result.onSuccess { release ->
                prefs.edit().putLong(PREF_LAST_UPDATE_CHECK, System.currentTimeMillis()).apply()
                _update.value = when {
                    Updater.isNewer(release.version, installedVersion) -> UpdateState.Available(release, installedVersion)
                    manual -> UpdateState.UpToDate(installedVersion, release.version)
                    else -> UpdateState.Hidden
                }
            }.onFailure { e ->
                if (manual) _update.value = UpdateState.Error(e.message ?: "Could not check for updates")
            }
        }
    }

    /** Downloads the release APK into the cache, verifies it against SHA256SUMS.txt, then installs. */
    fun downloadUpdate(release: ReleaseInfo) {
        if (updateJob?.isActive == true) return
        val ctx = getApplication<Application>()
        _update.value = UpdateState.Downloading(release, 0f)
        updateJob = viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    var last = -1
                    Updater.download(ctx, release, onProgress = { p ->
                        val pct = (p * 100).toInt()
                        if (pct != last) {
                            last = pct
                            _update.value = UpdateState.Downloading(release, p)
                        }
                    }, isCancelled = { _update.value !is UpdateState.Downloading })
                }
            }
            result.onSuccess { apk ->
                downloadedApk = apk
                installUpdate(release)
            }.onFailure { e ->
                if (_update.value is UpdateState.Downloading) {
                    _update.value = UpdateState.Error(e.message ?: "Download failed", release)
                }
            }
        }
    }

    /** Hands the verified APK to the system installer, asking for the install permission first if needed. */
    fun installUpdate(release: ReleaseInfo) {
        val ctx = getApplication<Application>()
        val apk = downloadedApk?.takeIf { it.isFile } ?: return downloadUpdate(release)
        if (!Updater.canInstall(ctx)) {
            _update.value = UpdateState.NeedsPermission(release)
            return
        }
        InstallReceiver.clear()
        _update.value = UpdateState.Installing(release)
        viewModelScope.launch {
            withContext(Dispatchers.IO) { runCatching { Updater.install(ctx, apk) } }
                .onFailure { e -> _update.value = UpdateState.Error(e.message ?: "Could not start the installer", release) }
        }
    }

    fun installPermissionIntent(): Intent = Updater.installPermissionIntent(getApplication())

    fun dismissUpdate() {
        updateJob?.cancel()
        _update.value = UpdateState.Hidden
    }

    fun setAutoUpdate(enabled: Boolean) {
        prefs.edit().putBoolean(PREF_AUTO_UPDATE, enabled).apply()
        _autoUpdate.value = enabled
    }

    private fun refreshModels() {
        val ctx = getApplication<Application>()
        viewModelScope.launch(Dispatchers.IO) {
            val ready = AiModel.entries.filter { ModelStore.isReady(ctx, it) }.toSet()
            val backends = AiModel.entries.mapNotNull { m -> prefs.getString(PREF_BACKEND + m.name, null)?.let { m to it } }.toMap()
            val upReady = UpscaleModel.entries.filter { ModelStore.isReady(ctx, it) }.toSet()
            val upBackend = prefs.getString(PREF_UPSCALE_BACKEND, null)
            val faceReady = ModelStore.isReady(ctx, FaceModel.DEFAULT)
            val faceBackend = prefs.getString(PREF_FACE_BACKEND, null)
            val stabReady = ModelStore.isReady(ctx, StabModel.DEFAULT)
            val stabBackend = prefs.getString(PREF_STAB_BACKEND, null)
            _ui.update {
                it.copy(
                    modelsReady = ready, lastBackend = backends, upscaleModelsReady = upReady,
                    lastUpscaleBackend = upBackend, faceModelReady = faceReady, lastFaceBackend = faceBackend,
                    stabModelReady = stabReady, lastStabBackend = stabBackend,
                )
            }
        }
    }

    private fun onFinished(done: JobState.Done) {
        val model = done.mode?.model
        val backend = done.backend
        if (model != null && backend != null && prefs.getString(PREF_BACKEND + model.name, null) != backend) {
            prefs.edit().putString(PREF_BACKEND + model.name, backend).apply()
        }
        val up = done.upscaleBackend
        if (up != null && prefs.getString(PREF_UPSCALE_BACKEND, null) != up) {
            prefs.edit().putString(PREF_UPSCALE_BACKEND, up).apply()
        }
        val face = done.faceBackend
        if (face != null && prefs.getString(PREF_FACE_BACKEND, null) != face) {
            prefs.edit().putString(PREF_FACE_BACKEND, face).apply()
        }
        val stab = done.stabBackend
        if (stab != null && prefs.getString(PREF_STAB_BACKEND, null) != stab) {
            prefs.edit().putString(PREF_STAB_BACKEND, stab).apply()
        }
        refreshModels()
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

    fun setMode(mode: InterpolationMode) {
        if (_ui.value.mode != mode) dismissFinished()
        prefs.edit().putString(PREF_MODE, mode.name).apply()
        _ui.update { it.copy(mode = mode) }
    }
    fun setHighQuality(value: Boolean) {
        if (_ui.value.highQuality != value) dismissFinished()
        prefs.edit().putBoolean(PREF_HIGH_QUALITY, value).apply()
        _ui.update { it.copy(highQuality = value) }
    }
    fun setCodec(codec: OutputCodec) {
        if (_ui.value.codec != codec) dismissFinished()
        _ui.update { it.copy(codec = codec) }
    }
    fun setTargetFps(fps: Int) {
        if (_ui.value.targetFps != fps) dismissFinished()
        _ui.update { it.copy(targetFps = fps) }
    }
    fun setUpscale(factor: UpscaleFactor) {
        if (_ui.value.upscale != factor) dismissFinished()
        prefs.edit().putString(PREF_UPSCALE, factor.name).apply()
        _ui.update {
            // "Original" frame rate needs something to do: an upscale factor or stabilization.
            val fps = if (factor == UpscaleFactor.OFF && it.stabilize == StabilizeMethod.OFF &&
                it.targetFps == TargetFps.ORIGINAL
            ) TargetFps.DEFAULT else it.targetFps
            it.copy(upscale = factor, targetFps = fps)
        }
    }
    fun setUpscaleModel(model: UpscaleModel) {
        if (_ui.value.upscaleModel != model) dismissFinished()
        prefs.edit().putString(PREF_UPSCALE_MODEL, model.name).apply()
        _ui.update { it.copy(upscaleModel = model) }
    }
    fun setFaceEnhance(value: Boolean) {
        if (_ui.value.faceEnhance != value) dismissFinished()
        prefs.edit().putBoolean(PREF_FACE_ENHANCE, value).apply()
        _ui.update { it.copy(faceEnhance = value) }
    }
    fun setStabilize(value: StabilizeMethod) {
        if (_ui.value.stabilize != value) dismissFinished()
        prefs.edit().putString(PREF_STABILIZE, value.name).apply()
        _ui.update {
            // Same rule as in setUpscale: Original with nothing to do is not a valid job.
            val fps = if (value == StabilizeMethod.OFF && it.upscale == UpscaleFactor.OFF &&
                it.targetFps == TargetFps.ORIGINAL
            ) TargetFps.DEFAULT else it.targetFps
            it.copy(stabilize = value, targetFps = fps)
        }
    }
    fun setStabilizeSmooth(value: StabilizeSmooth) {
        if (_ui.value.stabilizeSmooth != value) dismissFinished()
        prefs.edit().putString(PREF_STAB_SMOOTH, value.name).apply()
        _ui.update { it.copy(stabilizeSmooth = value) }
    }

    /** Hide a finished job card without dropping the selected video. */
    fun dismissFinished() {
        dismiss()
    }

    fun start() {
        val state = _ui.value
        val video = state.video ?: return
        rememberDismissed(null)
        InterpolateWorker.enqueue(
            getApplication(),
            video.uri,
            video.name,
            InterpolationOptions(
                mode = state.mode,
                codec = state.codec,
                targetFps = state.targetFps,
                highQuality = state.highQuality && state.mode.hasQualityOption,
                upscale = state.upscale,
                upscaleModel = state.upscaleModel,
                faceEnhance = state.faceEnhance,
                stabilize = state.stabilize,
                stabilizeSmooth = state.stabilizeSmooth,
            ),
            TargetFps.effective(state.targetFps, video.fps),
        )
    }

    fun cancel() = InterpolateWorker.cancel(getApplication())

    /** Hides a finished / failed / cancelled job card. */
    fun dismiss() {
        val id = lastJobId ?: return
        val current = job.value
        if (current is JobState.Done || current is JobState.Failed || current is JobState.Cancelled) {
            rememberDismissed(id)
        }
    }

    private fun rememberDismissed(id: java.util.UUID?) {
        dismissedJob.value = id
        prefs.edit().apply {
            if (id == null) remove(PREF_DISMISSED_JOB) else putString(PREF_DISMISSED_JOB, id.toString())
        }.apply()
    }

    fun reset() {
        dismiss()
        _ui.update { it.copy(video = null, thumbnail = null, probeError = null) }
    }

    private companion object {
        const val PREFS = "interpolate"
        const val PREF_DISMISSED_JOB = "dismissed_job"
        const val PREF_MODE = "mode"
        const val PREF_HIGH_QUALITY = "high_quality"
        const val PREF_BACKEND = "backend_"
        const val PREF_UPSCALE = "upscale"
        const val PREF_UPSCALE_MODEL = "upscale_model"
        const val PREF_UPSCALE_BACKEND = "upscale_backend"
        const val PREF_FACE_ENHANCE = "face_enhance"
        const val PREF_FACE_BACKEND = "face_backend"
        const val PREF_STABILIZE = "stabilize"
        const val PREF_STAB_SMOOTH = "stab_smooth"
        const val PREF_STAB_BACKEND = "stab_backend"
        const val PREF_AUTO_UPDATE = "auto_update_check"
        const val PREF_LAST_UPDATE_CHECK = "last_update_check"
        const val DAY_MS = 24L * 60 * 60 * 1000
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
            stage = progress.getString(InterpolateWorker.KEY_STAGE)
                ?.let { runCatching { Stage.valueOf(it) }.getOrNull() } ?: Stage.PROCESSING,
            backend = progress.getString(InterpolateWorker.KEY_BACKEND),
            upscaleBackend = progress.getString(InterpolateWorker.KEY_UPSCALE_BACKEND),
            stabBackend = progress.getString(InterpolateWorker.KEY_STAB_BACKEND),
            modelName = progress.getString(InterpolateWorker.KEY_MODEL_NAME),
        )
    }
    WorkInfo.State.SUCCEEDED -> outputData.getString(InterpolateWorker.KEY_OUTPUT)?.let {
        JobState.Done(
            output = it.toUri(),
            width = outputData.getInt(InterpolateWorker.KEY_OUT_WIDTH, 0),
            height = outputData.getInt(InterpolateWorker.KEY_OUT_HEIGHT, 0),
            sourceWidth = outputData.getInt(InterpolateWorker.KEY_SRC_WIDTH, 0),
            sourceHeight = outputData.getInt(InterpolateWorker.KEY_SRC_HEIGHT, 0),
            targetFps = outputData.getInt(InterpolateWorker.KEY_TARGET_FPS, TargetFps.DEFAULT),
            audioSkipped = outputData.getBoolean(InterpolateWorker.KEY_AUDIO_SKIPPED, false),
            mode = outputData.getString(InterpolateWorker.KEY_MODE)
                ?.let { runCatching { InterpolationMode.valueOf(it) }.getOrNull() },
            backend = outputData.getString(InterpolateWorker.KEY_BACKEND),
            upscale = outputData.getString(InterpolateWorker.KEY_UPSCALE)
                ?.let { runCatching { UpscaleFactor.valueOf(it) }.getOrNull() } ?: UpscaleFactor.OFF,
            upscaleModel = outputData.getString(InterpolateWorker.KEY_UPSCALE_MODEL)
                ?.let { runCatching { UpscaleModel.valueOf(it) }.getOrNull() },
            upscaleBackend = outputData.getString(InterpolateWorker.KEY_UPSCALE_BACKEND),
            faceEnhance = outputData.getBoolean(InterpolateWorker.KEY_FACE_ENHANCE, false),
            faceBackend = outputData.getString(InterpolateWorker.KEY_FACE_BACKEND),
            stabilize = outputData.getString(InterpolateWorker.KEY_STABILIZE)
                ?.let { runCatching { StabilizeMethod.valueOf(it) }.getOrNull() } ?: StabilizeMethod.OFF,
            stabBackend = outputData.getString(InterpolateWorker.KEY_STAB_BACKEND),
        )
    } ?: JobState.Failed("No output")
    WorkInfo.State.FAILED -> JobState.Failed(outputData.getString(InterpolateWorker.KEY_ERROR) ?: "Unknown error")
    WorkInfo.State.CANCELLED -> JobState.Cancelled
}
