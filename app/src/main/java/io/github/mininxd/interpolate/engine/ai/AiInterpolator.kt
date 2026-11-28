package io.github.mininxd.interpolate.engine.ai

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors

/**
 * Runs a frame interpolation network with LiteRT's CompiledModel API.
 *
 * Accelerators are tried in order NPU -> GPU -> GPU with CPU for unsupported ops -> CPU, and each
 * candidate must pass a test inference before it is accepted, so [backend] reports where the
 * model really runs. All LiteRT calls happen on one private thread: the GPU accelerator manages
 * its own EGL/OpenCL state and must not disturb the encoder's EGL context on the caller's thread.
 *
 * Images are float32 NHWC RGB in 0..1, rows top to bottom, sized [AiModel.inputWidth] x
 * [AiModel.inputHeight].
 */
class AiInterpolator private constructor(
    private val model: AiModel,
    private val executor: java.util.concurrent.ExecutorService,
    private val env: Environment,
    private val compiled: CompiledModel,
    private val inputs: Map<String, TensorBuffer>,
    private val outputs: Map<String, TensorBuffer>,
    val backend: AiBackend,
) : AutoCloseable {

    val width get() = model.inputWidth
    val height get() = model.inputHeight

    /** Synthesizes the frame at [t] between [a] (t = 0) and [b] (t = 1). RIFE ignores [t] (always 0.5). */
    fun interpolate(a: FloatArray, b: FloatArray, t: Float): FloatArray = onThread {
        runOnce(model, compiled, inputs, outputs, a, b, t)
    }

    override fun close() {
        runCatching {
            onThread {
                inputs.values.forEach { runCatching { it.close() } }
                outputs.values.forEach { runCatching { it.close() } }
                runCatching { compiled.close() }
                runCatching { env.close() }
            }
        }
        executor.shutdown()
    }

    private fun <T> onThread(block: () -> T): T = try {
        executor.submit(Callable { block() }).get()
    } catch (e: ExecutionException) {
        throw e.cause ?: e
    }

    companion object {
        private const val TAG = "AiInterpolator"

        // FILM exposes 27 outputs (flow pyramids and warped images); only this one is the result.
        private const val FILM_SIGNATURE = "serving_default"
        private const val FILM_IMAGE = "tf.__operators__.add_12"
        private val FILM_OUTPUTS = listOf("predict_flow") + (1..13).map { "predict_flow_$it" } +
            listOf(1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14).map { "tf.__operators__.add_$it" }

        /** Loads [file] and picks the fastest accelerator that works. [onStage] reports each attempt. */
        fun create(context: Context, model: AiModel, file: File, onStage: (AiBackend) -> Unit = {}): AiInterpolator {
            val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "litert-${model.name.lowercase()}") }
            try {
                return executor.submit(Callable { build(context, model, file, executor, onStage) }).get()
            } catch (e: ExecutionException) {
                executor.shutdown()
                throw e.cause ?: e
            } catch (e: Exception) {
                executor.shutdown()
                throw e
            }
        }

        private fun build(
            context: Context,
            model: AiModel,
            file: File,
            executor: java.util.concurrent.ExecutorService,
            onStage: (AiBackend) -> Unit,
        ): AiInterpolator {
            val env = runCatching { Environment.create(context, BuiltinNpuAcceleratorProvider(context)) }
                .onFailure { Log.i(TAG, "NPU environment unavailable: ${it.message}") }
                .getOrNull() ?: Environment.create(context)
            val available = runCatching { env.getAvailableAccelerators() }.getOrDefault(emptySet<Accelerator>())
            Log.i(TAG, "Available accelerators: $available")

            val attempts = buildList {
                if (Accelerator.NPU in available) add(AiBackend.NPU)
                if (Accelerator.GPU in available) {
                    add(AiBackend.GPU)
                    add(AiBackend.GPU_CPU)
                }
                add(AiBackend.CPU)
            }
            val probeA = FloatArray(model.inputWidth * model.inputHeight * 3) { (it % 97) / 96f }
            val probeB = FloatArray(probeA.size) { probeA[(it + 3 * 4) % probeA.size] }
            var lastError: Throwable? = null
            for (backend in attempts) {
                onStage(backend)
                var compiled: CompiledModel? = null
                var inputs: Map<String, TensorBuffer> = emptyMap()
                var outputs: Map<String, TensorBuffer> = emptyMap()
                try {
                    val options = when (backend) {
                        AiBackend.NPU -> CompiledModel.Options(Accelerator.NPU).disableAutoFallbackToCpu()
                        AiBackend.GPU -> CompiledModel.Options(Accelerator.GPU).disableAutoFallbackToCpu()
                        AiBackend.GPU_CPU -> CompiledModel.Options(Accelerator.GPU, Accelerator.CPU)
                        AiBackend.CPU -> CompiledModel.Options(Accelerator.CPU)
                    }
                    val started = android.os.SystemClock.elapsedRealtime()
                    val cm = CompiledModel.create(file.absolutePath, options, env)
                    compiled = cm
                    if (model == AiModel.FILM) {
                        inputs = listOf("time", "x0", "x1").associateWith { cm.createInputBuffer(it, FILM_SIGNATURE) }
                        outputs = FILM_OUTPUTS.associateWith { cm.createOutputBuffer(it, FILM_SIGNATURE) }
                    } else {
                        val ins = cm.createInputBuffers()
                        val outs = cm.createOutputBuffers()
                        inputs = mapOf("img0" to ins[0], "img1" to ins[1])
                        outputs = mapOf("out" to outs[0])
                    }
                    val result = runOnce(model, cm, inputs, outputs, probeA, probeB, 0.5f)
                    check(result.size == probeA.size) { "Unexpected output size ${result.size}" }
                    check(result.all { it.isFinite() }) { "Non-finite output" }
                    Log.i(TAG, "${model.name} running on $backend (${android.os.SystemClock.elapsedRealtime() - started} ms incl. test run)")
                    return AiInterpolator(model, executor, env, cm, inputs, outputs, backend)
                } catch (t: Throwable) {
                    Log.w(TAG, "${model.name} on $backend failed: ${t.message}")
                    lastError = t
                    inputs.values.forEach { runCatching { it.close() } }
                    outputs.values.forEach { runCatching { it.close() } }
                    runCatching { compiled?.close() }
                }
            }
            runCatching { env.close() }
            throw IllegalStateException("Could not run ${model.displayName} on this device: ${lastError?.message}", lastError)
        }

        private fun runOnce(
            model: AiModel,
            compiled: CompiledModel,
            inputs: Map<String, TensorBuffer>,
            outputs: Map<String, TensorBuffer>,
            a: FloatArray,
            b: FloatArray,
            t: Float,
        ): FloatArray = if (model == AiModel.FILM) {
            inputs.getValue("time").writeFloat(floatArrayOf(t))
            inputs.getValue("x0").writeFloat(a)
            inputs.getValue("x1").writeFloat(b)
            compiled.run(inputs, outputs, FILM_SIGNATURE)
            outputs.getValue(FILM_IMAGE).readFloat()
        } else {
            inputs.getValue("img0").writeFloat(a)
            inputs.getValue("img1").writeFloat(b)
            compiled.run(listOf(inputs.getValue("img0"), inputs.getValue("img1")), listOf(outputs.getValue("out")))
            outputs.getValue("out").readFloat()
        }
    }
}
