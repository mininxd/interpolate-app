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
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Runs a face restoration network ([FaceModel]) with LiteRT's CompiledModel API, trying
 * NPU -> GPU -> GPU with CPU -> CPU like [AiInterpolator] and [AiUpscaler]. Each candidate must
 * pass a test inference first, so [backend] is where the model really runs. All LiteRT calls
 * stay on one private thread so the GPU accelerator never touches the encoder's EGL context.
 *
 * [restore] takes float32 NCHW RGB in [-1, 1] for a [FaceModel.size] x [FaceModel.size] aligned
 * face crop and returns the same layout and range.
 */
class AiFaceEnhancer private constructor(
    val model: FaceModel,
    private val executor: ExecutorService,
    private val env: Environment,
    private val compiled: CompiledModel,
    private val input: TensorBuffer,
    private val output: TensorBuffer,
    val backend: AiBackend,
) : AutoCloseable {

    fun restore(face: FloatArray): FloatArray = onThread { runOnce(compiled, input, output, face) }

    override fun close() {
        runCatching {
            onThread {
                runCatching { input.close() }
                runCatching { output.close() }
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
        private const val TAG = "AiFaceEnhancer"

        fun create(context: Context, model: FaceModel, file: File, onStage: (AiBackend) -> Unit = {}): AiFaceEnhancer {
            val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "litert-face") }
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
            model: FaceModel,
            file: File,
            executor: ExecutorService,
            onStage: (AiBackend) -> Unit,
        ): AiFaceEnhancer {
            val env = runCatching { Environment.create(context, BuiltinNpuAcceleratorProvider(context)) }
                .onFailure { Log.i(TAG, "NPU environment unavailable: ${it.message}") }
                .getOrNull() ?: Environment.create(context)
            val available = runCatching { env.getAvailableAccelerators() }.getOrDefault(emptySet<Accelerator>())
            val attempts = buildList {
                if (Accelerator.NPU in available) add(AiBackend.NPU)
                if (Accelerator.GPU in available) {
                    add(AiBackend.GPU)
                    add(AiBackend.GPU_CPU)
                }
                add(AiBackend.CPU)
            }
            val pixels = model.size * model.size * 3
            val probe = FloatArray(pixels) { ((it % 89) / 88f) * 2f - 1f }
            var lastError: Throwable? = null
            for (backend in attempts) {
                onStage(backend)
                var compiled: CompiledModel? = null
                var ins: List<TensorBuffer> = emptyList()
                var outs: List<TensorBuffer> = emptyList()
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
                    ins = cm.createInputBuffers()
                    outs = cm.createOutputBuffers()
                    val result = runOnce(cm, ins[0], outs[0], probe)
                    check(result.size == pixels) { "Unexpected output size ${result.size}" }
                    check(result.all { it.isFinite() }) { "Non-finite output" }
                    Log.i(TAG, "${model.name} running on $backend (${android.os.SystemClock.elapsedRealtime() - started} ms incl. test run)")
                    return AiFaceEnhancer(model, executor, env, cm, ins[0], outs[0], backend)
                } catch (t: Throwable) {
                    Log.w(TAG, "${model.name} on $backend failed: ${t.message}")
                    lastError = t
                    ins.forEach { runCatching { it.close() } }
                    outs.forEach { runCatching { it.close() } }
                    runCatching { compiled?.close() }
                }
            }
            runCatching { env.close() }
            throw IllegalStateException("Could not run ${model.displayName} on this device: ${lastError?.message}", lastError)
        }

        private fun runOnce(
            compiled: CompiledModel,
            input: TensorBuffer,
            output: TensorBuffer,
            face: FloatArray,
        ): FloatArray {
            input.writeFloat(face)
            compiled.run(listOf(input), listOf(output))
            return output.readFloat()
        }
    }
}
