package io.github.mininxd.interpolate.ui

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.text.format.Formatter
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.FlowRowScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Science
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.Schedule
import androidx.compose.material.icons.rounded.SystemUpdate
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.SlowMotionVideo
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ButtonGroupDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ContainedLoadingIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LargeFlexibleTopAppBar
import androidx.compose.material3.LinearWavyProgressIndicator
import androidx.compose.material3.LoadingIndicator
import androidx.compose.material3.MaterialShapes
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.ToggleButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.toShape
import androidx.compose.runtime.Composable
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.RadioButton
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.mininxd.interpolate.R
import io.github.mininxd.interpolate.engine.InterpolationMode
import io.github.mininxd.interpolate.engine.ModeFamily
import io.github.mininxd.interpolate.engine.OutputCodec
import io.github.mininxd.interpolate.engine.StabilizeMethod
import io.github.mininxd.interpolate.engine.StabilizeSmooth
import io.github.mininxd.interpolate.engine.Stage
import io.github.mininxd.interpolate.engine.ai.AiModel
import io.github.mininxd.interpolate.engine.ai.FaceModel
import io.github.mininxd.interpolate.engine.ai.StabModel
import io.github.mininxd.interpolate.engine.ai.UpscaleFactor
import io.github.mininxd.interpolate.engine.ai.UpscaleModel
import io.github.mininxd.interpolate.engine.TargetFps
import io.github.mininxd.interpolate.engine.VideoInfo
import io.github.mininxd.interpolate.engine.VideoInterpolator
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun HomeScreen(viewModel: MainViewModel) {
    val ui by viewModel.ui.collectAsStateWithLifecycle()
    val job by viewModel.job.collectAsStateWithLifecycle()
    val update by viewModel.update.collectAsStateWithLifecycle()
    val autoUpdate by viewModel.autoUpdate.collectAsStateWithLifecycle()
    val context = LocalContext.current

    val pickMedia = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let(viewModel::select)
    }
    val openDocument = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let(viewModel::select)
    }
    val notifPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }

    val pickFromGallery = {
        pickMedia.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
    }
    val pickFromFiles = { openDocument.launch(arrayOf("video/*")) }
    val start = {
        if (Build.VERSION.SDK_INT >= 33) notifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        viewModel.start()
    }

    val scrollBehavior = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()
    val busy = job is JobState.Queued || job is JobState.Running
    val displayFps = TargetFps.sanitize(ui.targetFps)

    val interceptBack = busy ||
        job is JobState.Done || job is JobState.Failed || job is JobState.Cancelled ||
        (job is JobState.Idle && ui.video != null)
    BackHandler(enabled = interceptBack) {
        when (job) {
            is JobState.Done, is JobState.Failed, JobState.Cancelled, JobState.Idle -> viewModel.reset()
            is JobState.Queued, is JobState.Running -> Unit // stay on the progress screen; use Cancel to stop
        }
    }

    UpdateDialog(
        state = update,
        onDownload = viewModel::downloadUpdate,
        onInstall = viewModel::installUpdate,
        onAllowInstalls = { context.startActivity(viewModel.installPermissionIntent()) },
        onDismiss = viewModel::dismissUpdate,
    )

    Scaffold(
        modifier = Modifier.nestedScroll(scrollBehavior.nestedScrollConnection),
        topBar = {
            LargeFlexibleTopAppBar(
                title = { Text(stringResource(R.string.app_name)) },
                subtitle = { Text(stringResource(R.string.subtitle)) },
                actions = {
                    OverflowMenu(
                        version = viewModel.installedVersion,
                        autoUpdate = autoUpdate,
                        onCheck = { viewModel.checkForUpdates(manual = true) },
                        onAutoUpdate = viewModel::setAutoUpdate,
                    )
                },
                scrollBehavior = scrollBehavior,
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surfaceContainer,
                    scrolledContainerColor = MaterialTheme.colorScheme.surfaceContainer,
                ),
            )
        },
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
    ) { padding ->
        LazyColumn(
            modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(
                start = 16.dp, end = 16.dp,
                top = padding.calculateTopPadding() + 8.dp,
                bottom = padding.calculateBottomPadding() + 32.dp,
            ),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item(key = "source") {
                val video = ui.video
                val motion = MaterialTheme.motionScheme
                AnimatedContent(
                    targetState = when {
                        ui.loading -> 0
                        video == null -> 1
                        else -> 2
                    },
                    transitionSpec = {
                        (fadeIn(motion.defaultEffectsSpec()) +
                            scaleIn(motion.defaultSpatialSpec(), initialScale = 0.92f))
                            .togetherWith(fadeOut(motion.fastEffectsSpec()))
                    },
                    label = "source",
                ) { target ->
                    when (target) {
                        0 -> LoadingCard()
                        1 -> PickCard(ui.probeError, pickFromGallery, pickFromFiles)
                        else -> if (video != null) {
                            VideoCard(
                                video, ui.thumbnail, displayFps, ui.upscale,
                                enabled = !busy, onChange = pickFromGallery, onClear = viewModel::reset,
                            )
                        }
                    }
                }
            }

            if (ui.video != null) {
                item(key = "options") {
                    OptionsCard(
                        mode = ui.mode,
                        codec = ui.codec,
                        targetFps = ui.targetFps,
                        sourceWidth = ui.video!!.width,
                        sourceHeight = ui.video!!.height,
                        upscale = ui.upscale,
                        upscaleModel = ui.upscaleModel,
                        upscaleModelsReady = ui.upscaleModelsReady,
                        lastUpscaleBackend = ui.lastUpscaleBackend,
                        onUpscale = viewModel::setUpscale,
                        onUpscaleModel = viewModel::setUpscaleModel,
                        faceEnhance = ui.faceEnhance,
                        faceModelReady = ui.faceModelReady,
                        lastFaceBackend = ui.lastFaceBackend,
                        onFaceEnhance = viewModel::setFaceEnhance,
                        stabilize = ui.stabilize,
                        stabilizeSmooth = ui.stabilizeSmooth,
                        stabModelReady = ui.stabModelReady,
                        lastStabBackend = ui.lastStabBackend,
                        onStabilize = viewModel::setStabilize,
                        onStabilizeSmooth = viewModel::setStabilizeSmooth,
                        hevcAvailable = ui.hevcAvailable,
                        modelsReady = ui.modelsReady,
                        lastBackend = ui.lastBackend,
                        highQuality = ui.highQuality,
                        enabled = !busy,
                        onMode = viewModel::setMode,
                        onHighQuality = viewModel::setHighQuality,
                        onCodec = viewModel::setCodec,
                        onTargetFps = viewModel::setTargetFps,
                        onSettingChanged = viewModel::dismissFinished,
                    )
                }
                item(key = "job") {
                    Box(Modifier.animateContentSize(MaterialTheme.motionScheme.defaultSpatialSpec())) {
                        when (val j = job) {
                            JobState.Idle -> StartButton(displayFps, onClick = start)
                            JobState.Queued -> ProgressCard(displayFps, null, 0f, -1, Stage.PROCESSING, null, null, null, viewModel::cancel)
                            is JobState.Running -> ProgressCard(
                                displayFps, j.progress, j.renderFps, j.etaSeconds, j.stage, j.backend, j.upscaleBackend,
                                j.modelName, viewModel::cancel,
                                stabBackend = j.stabBackend,
                            )
                            is JobState.Done -> DoneCard(
                                j,
                                onOpen = { openVideo(context, j.output) },
                                onShare = { shareVideo(context, j.output) },
                                onAgain = viewModel::reset,
                            )
                            is JobState.Failed -> MessageCard(
                                icon = Icons.Rounded.ErrorOutline,
                                title = stringResource(R.string.failed_title),
                                body = j.message,
                                action = stringResource(R.string.retry),
                                onAction = start,
                            )
                            JobState.Cancelled -> MessageCard(
                                icon = Icons.Rounded.Close,
                                title = stringResource(R.string.cancelled_title),
                                body = null,
                                action = stringResource(R.string.retry),
                                onAction = start,
                            )
                        }
                    }
                }
            }

            item(key = "how") { HowItWorksCard() }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun LoadingCard() {
    Card(
        modifier = Modifier.fillMaxWidth().height(220.dp),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLowest),
    ) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { LoadingIndicator(Modifier.size(64.dp)) }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun PickCard(error: String?, onGallery: () -> Unit, onFiles: () -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLowest),
    ) {
        Column(
            Modifier.fillMaxWidth().padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Box(
                modifier = Modifier
                    .size(120.dp)
                    .clip(RoundedCornerShape(24.dp))
                    .background(MaterialTheme.colorScheme.primaryContainer),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    Icons.Rounded.SlowMotionVideo,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onPrimaryContainer,
                    modifier = Modifier.size(56.dp),
                )
            }
            Spacer(Modifier.height(20.dp))
            Text(
                stringResource(R.string.pick_title),
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(8.dp))
            Text(
                stringResource(R.string.pick_body),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center,
            )
            if (error != null) {
                Spacer(Modifier.height(12.dp))
                Text(error, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
            }
            Spacer(Modifier.height(24.dp))
            Button(
                onClick = onGallery,
                shapes = ButtonDefaults.shapes(),
                modifier = Modifier.fillMaxWidth().heightIn(min = ButtonDefaults.MediumContainerHeight),
                contentPadding = ButtonDefaults.contentPaddingFor(ButtonDefaults.MediumContainerHeight),
            ) {
                Icon(Icons.Rounded.VideoLibrary, null, Modifier.size(ButtonDefaults.iconSizeFor(ButtonDefaults.MediumContainerHeight)))
                Spacer(Modifier.width(ButtonDefaults.iconSpacingFor(ButtonDefaults.MediumContainerHeight)))
                Text(stringResource(R.string.pick_gallery), style = ButtonDefaults.textStyleFor(ButtonDefaults.MediumContainerHeight))
            }
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = onFiles, shapes = ButtonDefaults.shapes(), modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.FolderOpen, null, Modifier.size(ButtonDefaults.IconSize))
                Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                Text(stringResource(R.string.pick_files))
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun VideoCard(
    video: VideoInfo,
    thumbnail: android.graphics.Bitmap?,
    targetFps: Int,
    upscale: UpscaleFactor,
    enabled: Boolean,
    onChange: () -> Unit,
    onClear: () -> Unit,
) {
    val context = LocalContext.current
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLowest),
    ) {
        Box(
            Modifier
                .fillMaxWidth()
                .padding(8.dp)
                .aspectRatio(16f / 9f)
                .clip(RoundedCornerShape(24.dp))
                .background(MaterialTheme.colorScheme.surfaceContainerHighest),
            contentAlignment = Alignment.Center,
        ) {
            if (thumbnail != null) {
                Image(
                    bitmap = remember(thumbnail) { thumbnail.asImageBitmap() },
                    contentDescription = null,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize(),
                )
            } else {
                Icon(Icons.Rounded.Movie, null, Modifier.size(48.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Surface(
                modifier = Modifier.align(Alignment.BottomStart).padding(12.dp),
                shape = RoundedCornerShape(12.dp),
                color = MaterialTheme.colorScheme.primary,
                contentColor = MaterialTheme.colorScheme.onPrimary,
            ) {
                Text(
                    buildString {
                        val src = video.fps?.let { formatFps(it) } ?: "?"
                        append("$src → $targetFps fps")
                        if (upscale != UpscaleFactor.OFF) append(" · ${upscale.factor}×")
                    },
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
                    style = MaterialTheme.typography.labelLarge,
                )
            }
        }
        Column(Modifier.padding(start = 20.dp, end = 20.dp, bottom = 20.dp, top = 8.dp)) {
            Text(video.name, style = MaterialTheme.typography.titleLarge, maxLines = 2, overflow = TextOverflow.Ellipsis)
            Spacer(Modifier.height(10.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                InfoChip(Icons.Rounded.Layers, "${video.displayWidth}×${video.displayHeight}")
                InfoChip(Icons.Rounded.Speed, video.fps?.let { "${formatFps(it)} fps" } ?: stringResource(R.string.unknown))
                InfoChip(Icons.Rounded.PlayArrow, formatDuration(video.durationUs / 1_000_000))
                if (video.sizeBytes > 0) InfoChip(Icons.Rounded.Info, Formatter.formatShortFileSize(context, video.sizeBytes))
            }
            Spacer(Modifier.height(12.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween)) {
                FilledTonalButton(onClick = onChange, enabled = enabled, shapes = ButtonDefaults.shapes()) {
                    Icon(Icons.Rounded.VideoLibrary, null, Modifier.size(ButtonDefaults.IconSize))
                    Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                    Text(stringResource(R.string.change_video))
                }
                OutlinedButton(onClick = onClear, enabled = enabled, shapes = ButtonDefaults.shapes()) {
                    Icon(Icons.Rounded.Close, null, Modifier.size(ButtonDefaults.IconSize))
                }
            }
        }
    }
}

@Composable
private fun InfoChip(icon: ImageVector, label: String) {
    AssistChip(
        onClick = {},
        label = { Text(label) },
        leadingIcon = { Icon(icon, null, Modifier.size(AssistChipDefaults.IconSize)) },
    )
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun OptionsCard(
    mode: InterpolationMode,
    codec: OutputCodec,
    targetFps: Int,
    sourceWidth: Int,
    sourceHeight: Int,
    upscale: UpscaleFactor,
    upscaleModel: UpscaleModel,
    upscaleModelsReady: Set<UpscaleModel>,
    lastUpscaleBackend: String?,
    onUpscale: (UpscaleFactor) -> Unit,
    onUpscaleModel: (UpscaleModel) -> Unit,
    faceEnhance: Boolean,
    faceModelReady: Boolean,
    lastFaceBackend: String?,
    onFaceEnhance: (Boolean) -> Unit,
    stabilize: StabilizeMethod,
    stabilizeSmooth: StabilizeSmooth,
    stabModelReady: Boolean,
    lastStabBackend: String?,
    onStabilize: (StabilizeMethod) -> Unit,
    onStabilizeSmooth: (StabilizeSmooth) -> Unit,
    hevcAvailable: Boolean,
    modelsReady: Set<AiModel>,
    lastBackend: Map<AiModel, String>,
    highQuality: Boolean,
    enabled: Boolean,
    onMode: (InterpolationMode) -> Unit,
    onHighQuality: (Boolean) -> Unit,
    onCodec: (OutputCodec) -> Unit,
    onTargetFps: (Int) -> Unit,
    onSettingChanged: () -> Unit,
) {
    val fps = TargetFps.sanitize(targetFps)
    val plan = remember(codec, fps, sourceWidth, sourceHeight, upscale) {
        VideoInterpolator.planOutput(codec, sourceWidth, sourceHeight, fps, upscale)
    }
    val willDownscale = upscale == UpscaleFactor.OFF && plan != null &&
        (plan.width < sourceWidth * 0.95 || plan.height < sourceHeight * 0.95)

    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLowest),
    ) {
        Column(Modifier.padding(20.dp)) {
            Text(stringResource(R.string.fps_title), style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(10.dp))
            ConnectedChoice(
                options = TargetFps.OPTIONS.map { it to stringResource(R.string.fps_option, it) },
                selected = fps,
                enabled = enabled,
                onSelect = onTargetFps,
            )
            if (willDownscale && plan != null) {
                Spacer(Modifier.height(6.dp))
                Text(
                    stringResource(R.string.fps_downscale_preview, plan.width, plan.height, fps),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.height(18.dp))
            Text(stringResource(R.string.mode_title), style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(10.dp))
            ModePicker(mode, modelsReady, lastBackend, highQuality, enabled, onMode, onHighQuality, onSettingChanged)
            Spacer(Modifier.height(18.dp))
            UpscaleSection(
                upscale = upscale,
                model = upscaleModel,
                modelsReady = upscaleModelsReady,
                lastBackend = lastUpscaleBackend,
                sourceWidth = sourceWidth,
                sourceHeight = sourceHeight,
                fps = fps,
                plan = plan,
                enabled = enabled,
                onUpscale = onUpscale,
                onModel = onUpscaleModel,
            )
            Spacer(Modifier.height(18.dp))
            FaceEnhanceSection(
                faceEnhance = faceEnhance,
                modelReady = faceModelReady,
                lastBackend = lastFaceBackend,
                enabled = enabled,
                onFaceEnhance = onFaceEnhance,
            )
            Spacer(Modifier.height(18.dp))
            StabilizeSection(
                stabilize = stabilize,
                stabilizeSmooth = stabilizeSmooth,
                modelReady = stabModelReady,
                lastBackend = lastStabBackend,
                enabled = enabled,
                onStabilize = onStabilize,
                onStabilizeSmooth = onStabilizeSmooth,
            )
            Spacer(Modifier.height(18.dp))
            Text(stringResource(R.string.codec_title), style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(10.dp))
            ConnectedChoice(
                options = buildList {
                    add(OutputCodec.AVC to stringResource(R.string.codec_avc))
                    if (hevcAvailable) add(OutputCodec.HEVC to stringResource(R.string.codec_hevc))
                },
                selected = codec,
                enabled = enabled,
                onSelect = onCodec,
            )
            Spacer(Modifier.height(6.dp))
            Text(
                stringResource(if (codec == OutputCodec.AVC) R.string.codec_avc_desc else R.string.codec_hevc_desc),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun UpscaleSection(
    upscale: UpscaleFactor,
    model: UpscaleModel,
    modelsReady: Set<UpscaleModel>,
    lastBackend: String?,
    sourceWidth: Int,
    sourceHeight: Int,
    fps: Int,
    plan: io.github.mininxd.interpolate.engine.EncoderPlan?,
    enabled: Boolean,
    onUpscale: (UpscaleFactor) -> Unit,
    onModel: (UpscaleModel) -> Unit,
) {
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.upscale_title), style = MaterialTheme.typography.titleMedium)
        Tag(stringResource(R.string.experimental), MaterialTheme.colorScheme.tertiaryContainer, Icons.Rounded.Science)
    }
    Spacer(Modifier.height(10.dp))
    ConnectedChoice(
        options = listOf(
            UpscaleFactor.OFF to stringResource(R.string.upscale_off),
            UpscaleFactor.X2 to stringResource(R.string.upscale_x2),
            UpscaleFactor.X4 to stringResource(R.string.upscale_x4),
        ),
        selected = upscale,
        enabled = enabled,
        onSelect = onUpscale,
    )
    AnimatedVisibility(upscale != UpscaleFactor.OFF) {
        Column {
            Spacer(Modifier.height(6.dp))
            Text(
                stringResource(R.string.upscale_desc),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.Top) {
                Icon(Icons.Rounded.Info, null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.error)
                Spacer(Modifier.width(6.dp))
                Text(
                    stringResource(R.string.upscale_warning),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            if (plan != null) {
                val reqW = sourceWidth * upscale.factor
                val reqH = sourceHeight * upscale.factor
                Spacer(Modifier.height(6.dp))
                Text(
                    stringResource(R.string.upscale_output, plan.width, plan.height, fps),
                    style = MaterialTheme.typography.labelLarge,
                )
                val capped = plan.width < reqW * 0.95 || plan.height < reqH * 0.95
                if (capped) {
                    Spacer(Modifier.height(2.dp))
                    Text(
                        if (plan.width <= sourceWidth * 1.05) stringResource(R.string.upscale_no_gain, fps)
                        else stringResource(R.string.upscale_capped, reqW, reqH, fps, plan.width, plan.height),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            Spacer(Modifier.height(12.dp))
            Text(stringResource(R.string.upscale_model_title), style = MaterialTheme.typography.titleSmall)
            Spacer(Modifier.height(8.dp))
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                UpscaleModel.entries.forEach { m ->
                    UpscaleModelRow(
                        model = m,
                        selected = m == model,
                        enabled = enabled,
                        ready = m in modelsReady,
                        lastBackend = lastBackend,
                        onClick = { onModel(m) },
                    )
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun FaceEnhanceSection(
    faceEnhance: Boolean,
    modelReady: Boolean,
    lastBackend: String?,
    enabled: Boolean,
    onFaceEnhance: (Boolean) -> Unit,
) {
    val context = LocalContext.current
    val model = FaceModel.DEFAULT
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.face_title), style = MaterialTheme.typography.titleMedium)
        Tag(stringResource(R.string.experimental), MaterialTheme.colorScheme.tertiaryContainer, Icons.Rounded.Science)
    }
    Spacer(Modifier.height(10.dp))
    ConnectedChoice(
        options = listOf(
            false to stringResource(R.string.upscale_off),
            true to stringResource(R.string.face_on),
        ),
        selected = faceEnhance,
        enabled = enabled,
        onSelect = onFaceEnhance,
    )
    AnimatedVisibility(faceEnhance) {
        Column {
            Spacer(Modifier.height(6.dp))
            Text(
                stringResource(R.string.face_desc),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.Top) {
                Icon(Icons.Rounded.Info, null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.error)
                Spacer(Modifier.width(6.dp))
                Text(
                    stringResource(R.string.face_warning),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.Memory, null, Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text(
                    lastBackend?.let { stringResource(R.string.backend_last, it) } ?: stringResource(R.string.backend_order),
                    style = MaterialTheme.typography.labelMedium,
                )
            }
            Spacer(Modifier.height(2.dp))
            Text(
                if (modelReady) stringResource(R.string.model_ready, model.license)
                else stringResource(R.string.model_download, Formatter.formatShortFileSize(context, model.downloadBytes), model.license),
                style = MaterialTheme.typography.labelMedium,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun StabilizeSection(
    stabilize: StabilizeMethod,
    stabilizeSmooth: StabilizeSmooth,
    modelReady: Boolean,
    lastBackend: String?,
    enabled: Boolean,
    onStabilize: (StabilizeMethod) -> Unit,
    onStabilizeSmooth: (StabilizeSmooth) -> Unit,
) {
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.stab_title), style = MaterialTheme.typography.titleMedium)
        Tag(stringResource(R.string.experimental), MaterialTheme.colorScheme.tertiaryContainer, Icons.Rounded.Science)
    }
    Spacer(Modifier.height(10.dp))
    var family by rememberSaveable { mutableStateOf(stabilize.stabFamily) }
    var lastGpu by rememberSaveable {
        mutableStateOf(if (stabilize.stabFamily == StabilizeFamily.GPU) stabilize else StabilizeMethod.GPU)
    }
    var lastAi by rememberSaveable {
        mutableStateOf(if (stabilize.stabFamily == StabilizeFamily.AI) stabilize else StabilizeMethod.AI)
    }
    ConnectedChoice(
        options = listOf(
            StabilizeFamily.OFF to stringResource(R.string.stab_off),
            StabilizeFamily.GPU to stringResource(R.string.stab_family_gpu),
            StabilizeFamily.AI to stringResource(R.string.stab_family_ai),
        ),
        selected = family,
        enabled = enabled,
        onSelect = {
            if (family != it) {
                family = it
                onStabilize(
                    when (it) {
                        StabilizeFamily.OFF -> StabilizeMethod.OFF
                        StabilizeFamily.GPU -> lastGpu
                        StabilizeFamily.AI -> lastAi
                    },
                )
            }
        },
    )
    if (family != StabilizeFamily.OFF) {
        Spacer(Modifier.height(6.dp))
        Text(
            stringResource(
                if (family == StabilizeFamily.AI) R.string.mode_family_ai_desc
                else R.string.mode_family_classic_desc,
            ),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Spacer(Modifier.height(10.dp))
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            StabilizeMethod.entries.filter { it.stabFamily == family }.forEach { method ->
                StabilizeRow(
                    method = method,
                    selected = method == stabilize,
                    modelReady = modelReady,
                    lastBackend = lastBackend,
                    enabled = enabled,
                    onClick = {
                        when (family) {
                            StabilizeFamily.GPU -> lastGpu = method
                            StabilizeFamily.AI -> lastAi = method
                            StabilizeFamily.OFF -> Unit
                        }
                        onStabilize(method)
                    },
                )
            }
        }
        Spacer(Modifier.height(12.dp))
        Text(stringResource(R.string.stab_smooth_title), style = MaterialTheme.typography.titleSmall)
        Spacer(Modifier.height(8.dp))
        ConnectedChoice(
            options = listOf(
                StabilizeSmooth.WEAK to stringResource(R.string.stab_smooth_weak),
                StabilizeSmooth.NORMAL to stringResource(R.string.stab_smooth_normal),
                StabilizeSmooth.STRONG to stringResource(R.string.stab_smooth_strong),
            ),
            selected = stabilizeSmooth,
            enabled = enabled,
            onSelect = onStabilizeSmooth,
        )
        Spacer(Modifier.height(6.dp))
        Text(
            stringResource(R.string.stab_smooth_desc),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

private enum class StabilizeFamily { OFF, GPU, AI }

private val StabilizeMethod.stabFamily: StabilizeFamily
    get() = when (this) {
        StabilizeMethod.OFF -> StabilizeFamily.OFF
        StabilizeMethod.GPU, StabilizeMethod.GPU_HOMOGRAPHY -> StabilizeFamily.GPU
        StabilizeMethod.AI, StabilizeMethod.AI_MESH -> StabilizeFamily.AI
    }

private fun StabilizeMethod.labelRes(): Int = when (this) {
    StabilizeMethod.OFF -> R.string.stab_off
    StabilizeMethod.GPU -> R.string.stab_gpu
    StabilizeMethod.GPU_HOMOGRAPHY -> R.string.stab_gpu_homography
    StabilizeMethod.AI -> R.string.stab_ai
    StabilizeMethod.AI_MESH -> R.string.stab_ai_mesh
}

private fun StabilizeMethod.descRes(): Int = when (this) {
    StabilizeMethod.OFF -> R.string.stab_off_desc
    StabilizeMethod.GPU -> R.string.stab_gpu_desc
    StabilizeMethod.GPU_HOMOGRAPHY -> R.string.stab_gpu_homography_desc
    StabilizeMethod.AI -> R.string.stab_ai_desc
    StabilizeMethod.AI_MESH -> R.string.stab_ai_mesh_desc
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun StabilizeRow(
    method: StabilizeMethod,
    selected: Boolean,
    modelReady: Boolean,
    lastBackend: String?,
    enabled: Boolean,
    onClick: () -> Unit,
) {
    val context = LocalContext.current
    ChoiceRow(
        title = stringResource(method.labelRes()),
        selected = selected,
        enabled = enabled,
        onClick = onClick,
    ) {
        Spacer(Modifier.height(4.dp))
        Text(stringResource(method.descRes()), style = MaterialTheme.typography.bodySmall)
        if (method.usesAiFlow) {
            val model = StabModel.DEFAULT
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.Memory, null, Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text(
                    lastBackend?.let { stringResource(R.string.backend_last, it) }
                        ?: stringResource(R.string.backend_order),
                    style = MaterialTheme.typography.labelMedium,
                )
            }
            Spacer(Modifier.height(2.dp))
            Text(
                if (modelReady) stringResource(R.string.model_ready, model.license)
                else stringResource(R.string.model_download, Formatter.formatShortFileSize(context, model.downloadBytes), model.license),
                style = MaterialTheme.typography.labelMedium,
            )
        }
    }
}

private fun UpscaleModel.descRes(): Int = when (this) {
    UpscaleModel.GENERAL_X4V3 -> R.string.upscale_model_general_desc
    UpscaleModel.X4PLUS -> R.string.upscale_model_x4plus_desc
    UpscaleModel.ANIME_6B -> R.string.upscale_model_anime_desc
    UpscaleModel.REALCUGAN_PRO -> R.string.upscale_model_realcugan_desc
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun UpscaleModelRow(
    model: UpscaleModel,
    selected: Boolean,
    enabled: Boolean,
    ready: Boolean,
    lastBackend: String?,
    onClick: () -> Unit,
) {
    val context = LocalContext.current
    val corner by animateDpAsState(
        targetValue = if (selected) 28.dp else 12.dp,
        animationSpec = MaterialTheme.motionScheme.fastSpatialSpec(),
        label = "corner",
    )
    Surface(
        onClick = onClick,
        enabled = enabled,
        shape = RoundedCornerShape(corner),
        color = if (selected) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh,
        contentColor = if (selected) MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onSurface,
        modifier = Modifier.fillMaxWidth().semantics { this.selected = selected },
    ) {
        Row(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.Top) {
            RadioButton(selected = selected, onClick = null, enabled = enabled)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    itemVerticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(model.displayName, style = MaterialTheme.typography.titleSmall)
                    if (model == UpscaleModel.DEFAULT) Tag(stringResource(R.string.recommended), MaterialTheme.colorScheme.primaryContainer)
                }
                Spacer(Modifier.height(2.dp))
                Text(stringResource(model.descRes()), style = MaterialTheme.typography.bodySmall)
                AnimatedVisibility(selected) {
                    Column {
                        Spacer(Modifier.height(6.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Rounded.Memory, null, Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                lastBackend?.let { stringResource(R.string.backend_last, it) } ?: stringResource(R.string.backend_order),
                                style = MaterialTheme.typography.labelMedium,
                            )
                        }
                        Spacer(Modifier.height(2.dp))
                        Text(
                            if (ready) stringResource(R.string.model_ready, model.license)
                            else stringResource(R.string.model_download, Formatter.formatShortFileSize(context, model.downloadBytes), model.license),
                            style = MaterialTheme.typography.labelMedium,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun OverflowMenu(version: String, autoUpdate: Boolean, onCheck: () -> Unit, onAutoUpdate: (Boolean) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Box {
        androidx.compose.material3.IconButton(onClick = { open = true }) {
            Icon(Icons.Rounded.MoreVert, contentDescription = stringResource(R.string.more_options))
        }
        androidx.compose.material3.DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            androidx.compose.material3.DropdownMenuItem(
                text = { Text(stringResource(R.string.check_updates)) },
                leadingIcon = { Icon(Icons.Rounded.SystemUpdate, null) },
                onClick = {
                    open = false
                    onCheck()
                },
            )
            androidx.compose.material3.DropdownMenuItem(
                text = { Text(stringResource(R.string.check_updates_auto)) },
                leadingIcon = { Icon(Icons.Rounded.Schedule, null) },
                trailingIcon = { androidx.compose.material3.Checkbox(checked = autoUpdate, onCheckedChange = null) },
                onClick = { onAutoUpdate(!autoUpdate) },
            )
            androidx.compose.material3.HorizontalDivider()
            androidx.compose.material3.DropdownMenuItem(
                text = { Text(stringResource(R.string.about_version, version)) },
                leadingIcon = { Icon(Icons.Rounded.Info, null) },
                enabled = false,
                onClick = {},
            )
        }
    }
}

@Composable
private fun UpdateDialog(
    state: UpdateState,
    onDownload: (io.github.mininxd.interpolate.update.ReleaseInfo) -> Unit,
    onInstall: (io.github.mininxd.interpolate.update.ReleaseInfo) -> Unit,
    onAllowInstalls: () -> Unit,
    onDismiss: () -> Unit,
) {
    if (state == UpdateState.Hidden) return
    val context = LocalContext.current
    androidx.compose.material3.AlertDialog(
        onDismissRequest = onDismiss,
        icon = { Icon(Icons.Rounded.SystemUpdate, null) },
        title = {
            Text(
                when (state) {
                    UpdateState.Checking -> stringResource(R.string.update_checking)
                    is UpdateState.UpToDate -> stringResource(R.string.update_latest)
                    is UpdateState.Available -> stringResource(R.string.update_available, state.release.version)
                    is UpdateState.Downloading -> stringResource(R.string.update_downloading, state.release.version)
                    is UpdateState.NeedsPermission -> stringResource(R.string.update_permission_title)
                    is UpdateState.Installing -> stringResource(R.string.update_installing)
                    is UpdateState.Error -> stringResource(R.string.update_error_title)
                    UpdateState.Hidden -> ""
                },
                textAlign = TextAlign.Center,
            )
        },
        text = {
            Column(Modifier.fillMaxWidth()) {
                when (state) {
                    UpdateState.Checking -> LinearWavyProgressIndicatorCompat()
                    is UpdateState.UpToDate -> Text(stringResource(R.string.update_latest_body, state.installed, state.latest))
                    is UpdateState.Available -> {
                        Text(
                            stringResource(
                                R.string.update_available_body, state.installed, state.release.version,
                                android.text.format.Formatter.formatShortFileSize(context, state.release.apkSize),
                            ),
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        if (state.release.notes.isNotBlank()) {
                            Spacer(Modifier.height(12.dp))
                            Text(stringResource(R.string.update_notes), style = MaterialTheme.typography.titleSmall)
                            Spacer(Modifier.height(4.dp))
                            Box(
                                Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 280.dp)
                                    .verticalScroll(androidx.compose.foundation.rememberScrollState()),
                            ) {
                                Text(plainNotes(state.release.notes), style = MaterialTheme.typography.bodySmall)
                            }
                        }
                    }
                    is UpdateState.Downloading -> {
                        Text(stringResource(R.string.update_downloading_body), style = MaterialTheme.typography.bodyMedium)
                        Spacer(Modifier.height(12.dp))
                        androidx.compose.material3.LinearProgressIndicator(progress = { state.progress }, modifier = Modifier.fillMaxWidth())
                        Spacer(Modifier.height(6.dp))
                        Text("${(state.progress * 100).toInt()}%", style = MaterialTheme.typography.labelLarge)
                    }
                    is UpdateState.NeedsPermission -> Text(stringResource(R.string.update_permission_body))
                    is UpdateState.Installing -> Text(stringResource(R.string.update_installing_body))
                    is UpdateState.Error -> Text(state.message)
                    UpdateState.Hidden -> Unit
                }
            }
        },
        confirmButton = {
            when (state) {
                is UpdateState.Available -> androidx.compose.material3.TextButton(onClick = { onDownload(state.release) }) {
                    Text(stringResource(R.string.update_download))
                }
                is UpdateState.NeedsPermission -> Row {
                    androidx.compose.material3.TextButton(onClick = onAllowInstalls) { Text(stringResource(R.string.update_allow)) }
                    androidx.compose.material3.TextButton(onClick = { onInstall(state.release) }) { Text(stringResource(R.string.update_install)) }
                }
                is UpdateState.Error -> if (state.release != null) {
                    androidx.compose.material3.TextButton(onClick = { onDownload(state.release) }) { Text(stringResource(R.string.retry)) }
                }
                else -> androidx.compose.material3.TextButton(onClick = onDismiss) { Text(stringResource(R.string.update_ok)) }
            }
        },
        dismissButton = {
            when (state) {
                is UpdateState.Available, is UpdateState.NeedsPermission, is UpdateState.Error ->
                    androidx.compose.material3.TextButton(onClick = onDismiss) { Text(stringResource(R.string.update_later)) }
                is UpdateState.Downloading ->
                    androidx.compose.material3.TextButton(onClick = onDismiss) { Text(stringResource(R.string.cancel)) }
                else -> Unit
            }
        },
    )
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun LinearWavyProgressIndicatorCompat() = LinearWavyProgressIndicator(Modifier.fillMaxWidth())

/** Release notes are Markdown; show them as readable plain text. */
private fun plainNotes(md: String): String = md.lineSequence().joinToString("\n") { line ->
    line.replace(Regex("^#{1,6}\\s*"), "")
        .replace(Regex("^\\s*[-*]\\s+"), "• ")
        .replace("**", "")
        .replace(Regex("`([^`]*)`"), "$1")
        .replace(Regex("\\[([^\\]]+)]\\([^)]*\\)"), "$1")
}.trim()

private fun InterpolationMode.labelRes(): Int = when (this) {
    InterpolationMode.DUPLICATE -> R.string.mode_duplicate
    InterpolationMode.BLEND -> R.string.mode_blend
    InterpolationMode.BLOCK_MATCHING -> R.string.mode_block
    InterpolationMode.MOTION_ADAPTIVE -> R.string.mode_adaptive
    InterpolationMode.BLOCK_MATCHING_OBMC -> R.string.mode_obmc
    InterpolationMode.MC_MEDIAN -> R.string.mode_median
    InterpolationMode.OPTICAL_FLOW -> R.string.mode_flow
    InterpolationMode.PHASE_BASED -> R.string.mode_phase
    InterpolationMode.SPLATTING -> R.string.mode_splat
    InterpolationMode.RIFE -> R.string.mode_rife
    InterpolationMode.FILM -> R.string.mode_film
}

private fun InterpolationMode.subRes(): Int? = when (this) {
    InterpolationMode.DUPLICATE -> R.string.mode_duplicate_sub
    InterpolationMode.BLEND -> R.string.mode_blend_sub
    InterpolationMode.BLOCK_MATCHING -> R.string.mode_block_sub
    InterpolationMode.MOTION_ADAPTIVE -> null
    InterpolationMode.BLOCK_MATCHING_OBMC -> R.string.mode_obmc_sub
    InterpolationMode.MC_MEDIAN -> null
    InterpolationMode.OPTICAL_FLOW -> R.string.mode_flow_sub
    InterpolationMode.PHASE_BASED -> null
    InterpolationMode.SPLATTING -> R.string.mode_splat_sub
    InterpolationMode.RIFE -> R.string.mode_rife_sub
    InterpolationMode.FILM -> R.string.mode_film_sub
}

private fun InterpolationMode.descRes(): Int = when (this) {
    InterpolationMode.DUPLICATE -> R.string.mode_duplicate_desc
    InterpolationMode.BLEND -> R.string.mode_blend_desc
    InterpolationMode.BLOCK_MATCHING -> R.string.mode_block_desc
    InterpolationMode.MOTION_ADAPTIVE -> R.string.mode_adaptive_desc
    InterpolationMode.BLOCK_MATCHING_OBMC -> R.string.mode_obmc_desc
    InterpolationMode.MC_MEDIAN -> R.string.mode_median_desc
    InterpolationMode.OPTICAL_FLOW -> R.string.mode_flow_desc
    InterpolationMode.PHASE_BASED -> R.string.mode_phase_desc
    InterpolationMode.SPLATTING -> R.string.mode_splat_desc
    InterpolationMode.RIFE -> R.string.mode_rife_desc
    InterpolationMode.FILM -> R.string.mode_film_desc
}

/**
 * Family switch (connected toggle group) plus the modes of that family as selectable rows.
 * The selected row morphs to a rounder shape, Material 3 Expressive style.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ModePicker(
    mode: InterpolationMode,
    modelsReady: Set<AiModel>,
    lastBackend: Map<AiModel, String>,
    highQuality: Boolean,
    enabled: Boolean,
    onMode: (InterpolationMode) -> Unit,
    onHighQuality: (Boolean) -> Unit,
    onSettingChanged: () -> Unit,
) {
    var family by rememberSaveable { mutableStateOf(mode.family) }
    ConnectedChoice(
        options = listOf(
            ModeFamily.CLASSIC to stringResource(R.string.mode_family_classic),
            ModeFamily.AI to stringResource(R.string.mode_family_ai),
        ),
        selected = family,
        enabled = enabled,
        onSelect = {
            if (family != it) {
                family = it
                onSettingChanged()
            }
        },
    )
    Spacer(Modifier.height(6.dp))
    Text(
        stringResource(if (family == ModeFamily.AI) R.string.mode_family_ai_desc else R.string.mode_family_classic_desc),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Spacer(Modifier.height(10.dp))
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        InterpolationMode.entries.filter { it.family == family }.forEach { m ->
            ModeRow(
                mode = m,
                selected = m == mode,
                enabled = enabled,
                modelReady = m.model?.let { it in modelsReady } ?: true,
                lastBackend = m.model?.let { lastBackend[it] },
                highQuality = highQuality,
                onClick = { onMode(m) },
                onHighQuality = onHighQuality,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ModeRow(
    mode: InterpolationMode,
    selected: Boolean,
    enabled: Boolean,
    modelReady: Boolean,
    lastBackend: String?,
    highQuality: Boolean,
    onClick: () -> Unit,
    onHighQuality: (Boolean) -> Unit,
) {
    val context = LocalContext.current
    ChoiceRow(
        title = stringResource(mode.labelRes()) + (mode.subRes()?.let { " (" + stringResource(it) + ")" } ?: ""),
        selected = selected,
        enabled = enabled,
        onClick = onClick,
        titleExtras = {
            if (mode == InterpolationMode.DEFAULT) Tag(stringResource(R.string.recommended), MaterialTheme.colorScheme.primaryContainer)
            if (mode.experimental) Tag(stringResource(R.string.experimental), MaterialTheme.colorScheme.tertiaryContainer, Icons.Rounded.Science)
        },
    ) {
        Spacer(Modifier.height(4.dp))
        Text(stringResource(mode.descRes()), style = MaterialTheme.typography.bodySmall)
        if (mode.hasQualityOption) {
            Spacer(Modifier.height(8.dp))
            ConnectedChoice(
                options = if (mode.family == ModeFamily.AI) {
                    listOf(false to stringResource(R.string.mode_rife_fast), true to stringResource(R.string.mode_rife_hq))
                } else {
                    listOf(false to stringResource(R.string.mode_block_fast), true to stringResource(R.string.mode_block_hq))
                },
                selected = highQuality,
                enabled = enabled,
                onSelect = onHighQuality,
            )
        }
        val model = mode.model
        if (model != null) {
            Spacer(Modifier.height(6.dp))
            Text(
                stringResource(R.string.ai_resolution_note, model.inputWidth, model.inputHeight),
                style = MaterialTheme.typography.bodySmall,
            )
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.Memory, null, Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text(
                    lastBackend?.let { stringResource(R.string.backend_last, it) } ?: stringResource(R.string.backend_order),
                    style = MaterialTheme.typography.labelMedium,
                )
            }
            Spacer(Modifier.height(2.dp))
            Text(
                if (modelReady) stringResource(R.string.model_ready, model.license)
                else stringResource(R.string.model_download, Formatter.formatShortFileSize(context, model.sizeBytes), model.license),
                style = MaterialTheme.typography.labelMedium,
            )
        }
    }
}

/** Shared method-card used by the interpolation and stabilize pickers. */
@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ChoiceRow(
    title: String,
    selected: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
    titleExtras: @Composable FlowRowScope.() -> Unit = {},
    expandedContent: @Composable ColumnScope.() -> Unit = {},
) {
    val corner by animateDpAsState(
        targetValue = if (selected) 28.dp else 12.dp,
        animationSpec = MaterialTheme.motionScheme.fastSpatialSpec(),
        label = "corner",
    )
    Surface(
        onClick = onClick,
        enabled = enabled,
        shape = RoundedCornerShape(corner),
        color = if (selected) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh,
        contentColor = if (selected) MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onSurface,
        modifier = Modifier.fillMaxWidth().semantics { this.selected = selected },
    ) {
        Row(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.Top) {
            RadioButton(selected = selected, onClick = null, enabled = enabled)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    itemVerticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(title, style = MaterialTheme.typography.titleSmall)
                    titleExtras()
                }
                AnimatedVisibility(selected) {
                    Column(content = expandedContent)
                }
            }
        }
    }
}

@Composable
private fun Tag(text: String, color: androidx.compose.ui.graphics.Color, icon: ImageVector? = null) {
    Surface(shape = RoundedCornerShape(8.dp), color = color) {
        Row(
            Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (icon != null) {
                Icon(icon, null, Modifier.size(12.dp))
                Spacer(Modifier.width(4.dp))
            }
            Text(text, style = MaterialTheme.typography.labelSmall)
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun BackendPill(text: String) {
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLowest.copy(alpha = 0.7f),
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        Row(Modifier.padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Rounded.Memory, null, Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(text, style = MaterialTheme.typography.labelLarge)
        }
    }
}

/** Material 3 Expressive connected button group built from [ToggleButton]s. */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun <T> ConnectedChoice(
    options: List<Pair<T, String>>,
    selected: T,
    enabled: Boolean,
    onSelect: (T) -> Unit,
) {
    Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween),
    ) {
        options.forEachIndexed { index, (value, label) ->
            ToggleButton(
                checked = value == selected,
                onCheckedChange = { onSelect(value) },
                enabled = enabled,
                modifier = Modifier.weight(1f),
                shapes = when {
                    options.size == 1 -> ButtonGroupDefaults.connectedMiddleButtonShapes(shape = MaterialTheme.shapes.extraLarge)
                    index == 0 -> ButtonGroupDefaults.connectedLeadingButtonShapes()
                    index == options.lastIndex -> ButtonGroupDefaults.connectedTrailingButtonShapes()
                    else -> ButtonGroupDefaults.connectedMiddleButtonShapes()
                },
            ) {
                Text(label, maxLines = 1)
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun StartButton(targetFps: Int, onClick: () -> Unit) {
    val height = ButtonDefaults.LargeContainerHeight
    Button(
        onClick = onClick,
        shapes = ButtonDefaults.shapes(),
        modifier = Modifier.fillMaxWidth().heightIn(min = height),
        contentPadding = ButtonDefaults.contentPaddingFor(height),
    ) {
        Icon(Icons.Rounded.AutoAwesome, null, Modifier.size(ButtonDefaults.iconSizeFor(height)))
        Spacer(Modifier.width(ButtonDefaults.iconSpacingFor(height)))
        Text(
            stringResource(R.string.start, targetFps),
            style = ButtonDefaults.textStyleFor(height),
        )
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ProgressCard(
    targetFps: Int,
    progress: Float?,
    renderFps: Float,
    etaSeconds: Long,
    stage: Stage,
    backend: String?,
    upscaleBackend: String?,
    modelName: String?,
    onCancel: () -> Unit,
    stabBackend: String? = null,
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer),
    ) {
        Column(Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            ContainedLoadingIndicator(
                modifier = Modifier.size(88.dp),
                containerColor = MaterialTheme.colorScheme.primary,
                indicatorColor = MaterialTheme.colorScheme.onPrimary,
            )
            Spacer(Modifier.height(16.dp))
            Text(
                when {
                    progress == null -> stringResource(R.string.queued)
                    stage == Stage.DOWNLOADING_MODEL -> stringResource(R.string.downloading_model, modelName ?: "")
                    stage == Stage.PREPARING_MODEL -> stringResource(R.string.preparing_title)
                    stage == Stage.ANALYZING -> stringResource(R.string.analyzing_title)
                    else -> stringResource(R.string.working, targetFps)
                },
                style = MaterialTheme.typography.titleLarge,
                color = MaterialTheme.colorScheme.onPrimaryContainer,
                textAlign = TextAlign.Center,
            )
            val preparing = stage == Stage.PREPARING_MODEL
            if (preparing && (upscaleBackend ?: backend) != null) {
                Spacer(Modifier.height(8.dp))
                BackendPill(stringResource(R.string.preparing_backend, (upscaleBackend ?: backend)!!))
            } else if (!preparing) {
                if (backend != null) {
                    Spacer(Modifier.height(8.dp))
                    BackendPill(stringResource(R.string.running_on, backend))
                }
                if (upscaleBackend != null) {
                    Spacer(Modifier.height(8.dp))
                    BackendPill(stringResource(R.string.upscaling_on, upscaleBackend))
                }
                if (stabBackend != null) {
                    Spacer(Modifier.height(8.dp))
                    BackendPill(stringResource(R.string.running_on, stabBackend))
                }
            }
            Spacer(Modifier.height(4.dp))
            AnimatedVisibility(progress != null && stage != Stage.PREPARING_MODEL) {
                Text(
                    "${((progress ?: 0f) * 100).toInt()}%",
                    style = MaterialTheme.typography.displaySmall,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                )
            }
            Spacer(Modifier.height(12.dp))
            if (progress == null || stage == Stage.PREPARING_MODEL) {
                LinearWavyProgressIndicator(Modifier.fillMaxWidth())
            } else {
                LinearWavyProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
            }
            if (progress != null && renderFps > 0f && stage == Stage.PROCESSING) {
                Spacer(Modifier.height(8.dp))
                Text(
                    stringResource(R.string.speed_fmt, renderFps, if (etaSeconds >= 0) formatDuration(etaSeconds) else "–"),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                )
            }
            Spacer(Modifier.height(16.dp))
            OutlinedButton(onClick = onCancel, shapes = ButtonDefaults.shapes()) {
                Icon(Icons.Rounded.Close, null, Modifier.size(ButtonDefaults.IconSize))
                Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                Text(stringResource(R.string.cancel))
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun DoneCard(done: JobState.Done, onOpen: () -> Unit, onShare: () -> Unit, onAgain: () -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.tertiaryContainer),
    ) {
        Column(Modifier.padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Box(
                Modifier
                    .size(96.dp)
                    .clip(MaterialShapes.Sunny.toShape())
                    .background(MaterialTheme.colorScheme.tertiary),
                contentAlignment = Alignment.Center,
            ) {
                Icon(Icons.Rounded.AutoAwesome, null, Modifier.size(44.dp), tint = MaterialTheme.colorScheme.onTertiary)
            }
            Spacer(Modifier.height(16.dp))
            Text(
                stringResource(R.string.done_title, done.targetFps),
                style = MaterialTheme.typography.titleLarge,
                color = MaterialTheme.colorScheme.onTertiaryContainer,
                textAlign = TextAlign.Center,
            )
            Text(
                if (done.width > 0) stringResource(R.string.done_meta, done.width, done.height, done.targetFps)
                else stringResource(R.string.done_body),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onTertiaryContainer,
                textAlign = TextAlign.Center,
            )
            val modeName = done.mode?.let { stringResource(it.labelRes()) }
            if (modeName != null) {
                Spacer(Modifier.height(8.dp))
                BackendPill(if (done.backend != null) stringResource(R.string.ran_on, modeName, done.backend) else modeName)
            }
            if (done.upscale != UpscaleFactor.OFF && done.upscaleModel != null) {
                Spacer(Modifier.height(8.dp))
                BackendPill(
                    stringResource(R.string.upscaled_with, done.upscale.factor, done.upscaleModel.displayName, done.upscaleBackend ?: "?"),
                )
            }
            if (done.faceEnhance) {
                Spacer(Modifier.height(8.dp))
                BackendPill(stringResource(R.string.face_enhanced_with, done.faceBackend ?: "?"))
            }
            if (done.stabilize.isOn) {
                Spacer(Modifier.height(8.dp))
                BackendPill(
                    when (done.stabilize) {
                        StabilizeMethod.GPU_HOMOGRAPHY -> stringResource(R.string.stabilized_gpu_homography)
                        StabilizeMethod.AI -> stringResource(R.string.stabilized_ai, done.stabBackend ?: "?")
                        StabilizeMethod.AI_MESH -> stringResource(R.string.stabilized_ai_mesh, done.stabBackend ?: "?")
                        else -> stringResource(R.string.stabilized_gpu)
                    },
                )
            }
            if (done.downscaled) {
                Spacer(Modifier.height(6.dp))
                Text(
                    stringResource(R.string.done_downscaled, done.width, done.height, done.targetFps),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                    textAlign = TextAlign.Center,
                )
            }
            if (done.audioSkipped) {
                Spacer(Modifier.height(6.dp))
                Text(
                    stringResource(R.string.no_audio_note),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                    textAlign = TextAlign.Center,
                )
            }
            Spacer(Modifier.height(16.dp))
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween),
            ) {
                Button(
                    onClick = onOpen,
                    shapes = ButtonDefaults.shapes(),
                    modifier = Modifier.weight(1f),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.tertiary,
                        contentColor = MaterialTheme.colorScheme.onTertiary,
                    ),
                ) {
                    Icon(Icons.Rounded.PlayArrow, null, Modifier.size(ButtonDefaults.IconSize))
                    Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                    Text(stringResource(R.string.open))
                }
                FilledTonalButton(onClick = onShare, shapes = ButtonDefaults.shapes(), modifier = Modifier.weight(1f)) {
                    Icon(Icons.Rounded.Share, null, Modifier.size(ButtonDefaults.IconSize))
                    Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                    Text(stringResource(R.string.share))
                }
            }
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = onAgain, shapes = ButtonDefaults.shapes(), modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.Refresh, null, Modifier.size(ButtonDefaults.IconSize))
                Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                Text(stringResource(R.string.again))
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun MessageCard(icon: ImageVector, title: String, body: String?, action: String, onAction: () -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
    ) {
        Column(Modifier.padding(20.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(icon, null, tint = MaterialTheme.colorScheme.onErrorContainer)
                Spacer(Modifier.width(12.dp))
                Text(title, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onErrorContainer)
            }
            if (body != null) {
                Spacer(Modifier.height(8.dp))
                Text(body, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onErrorContainer)
            }
            Spacer(Modifier.height(12.dp))
            Button(onClick = onAction, shapes = ButtonDefaults.shapes()) {
                Icon(Icons.Rounded.Refresh, null, Modifier.size(ButtonDefaults.IconSize))
                Spacer(Modifier.width(ButtonDefaults.IconSpacing))
                Text(action)
            }
        }
    }
}

@Composable
private fun HowItWorksCard() {
    Card(
        modifier = Modifier.fillMaxWidth().navigationBarsPadding(),
        shape = MaterialTheme.shapes.extraLarge,
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerHigh),
    ) {
        Column(Modifier.padding(20.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.Info, null, tint = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.width(12.dp))
                Text(stringResource(R.string.how_title), style = MaterialTheme.typography.titleMedium)
            }
            Spacer(Modifier.height(8.dp))
            Text(
                stringResource(R.string.how_body),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private fun formatFps(fps: Float): String =
    if (kotlin.math.abs(fps - Math.round(fps)) < 0.05f) Math.round(fps).toString()
    else String.format(Locale.US, "%.2f", fps)

private fun formatDuration(totalSeconds: Long): String {
    val s = totalSeconds.coerceAtLeast(0)
    val h = s / 3600
    val m = (s % 3600) / 60
    val sec = s % 60
    return if (h > 0) String.format(Locale.US, "%d:%02d:%02d", h, m, sec) else String.format(Locale.US, "%d:%02d", m, sec)
}

private fun openVideo(context: android.content.Context, uri: Uri) {
    val intent = Intent(Intent.ACTION_VIEW).setDataAndType(uri, "video/mp4").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    try {
        context.startActivity(intent)
    } catch (_: ActivityNotFoundException) {
    }
}

private fun shareVideo(context: android.content.Context, uri: Uri) {
    val send = Intent(Intent.ACTION_SEND).setType("video/mp4").putExtra(Intent.EXTRA_STREAM, uri)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(send, null))
}
