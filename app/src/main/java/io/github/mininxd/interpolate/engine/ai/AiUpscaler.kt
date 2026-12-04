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
 * Runs a super-resolution tile network ([UpscaleModel.tile] in, [UpscaleModel.scale]x out) with LiteRT's CompiledModel API,
 * trying NPU -> GPU -> GPU with CPU -> CPU like [AiInterpolator]. Each candidate must pass a test
 * tile first, so [backend] is where the model really runs. All LiteRT calls stay on one private
 * thread so the GPU accelerator never touches the encoder's EGL context.
 *
 * [upscale] takes float32 NHWC RGB in 0..1 and returns float32 NHWC RGB in 0..1 (rows top to bottom).
 */
class AiUpscaler private constructor(
    val model: UpscaleModel,
    private val executor: ExecutorService,
    private val env: Environment,
    private val compiled: CompiledModel,
    private val input: TensorBuffer,
    private val output: TensorBuffer,
    val backend: AiBackend,
) : AutoCloseable {

    fun upscale(tile: FloatArray): FloatArray = onThread { runOnce(model, compiled, input, output, tile) }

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
        private const val TAG = "AiUpscaler"

        fun create(context: Context, model: UpscaleModel, file: File, onStage: (AiBackend) -> Unit = {}): AiUpscaler {
            val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "litert-upscale") }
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
            model: UpscaleModel,
            file: File,
            executor: ExecutorService,
            onStage: (AiBackend) -> Unit,
        ): AiUpscaler {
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
            val inSize = model.tile
            val outSize = model.tile * model.scale
            val probe = FloatArray(inSize * inSize * 3) { (it % 89) / 88f }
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
                    val result = runOnce(model, cm, ins[0], outs[0], probe)
                    check(result.size == outSize * outSize * 3) { "Unexpected output size ${result.size}" }
                    check(result.all { it.isFinite() }) { "Non-finite output" }
                    Log.i(TAG, "${model.name} running on $backend (${android.os.SystemClock.elapsedRealtime() - started} ms incl. test tile)")
                    return AiUpscaler(model, executor, env, cm, ins[0], outs[0], backend)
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
            model: UpscaleModel,
            compiled: CompiledModel,
            input: TensorBuffer,
            output: TensorBuffer,
            tile: FloatArray,
        ): FloatArray {
            input.writeFloat(tile)
            compiled.run(listOf(input), listOf(output))
            val raw = output.readFloat()
            if (!model.outputNchw) return raw
            // [1, 3, H, W] -> [1, H, W, 3]
            val outSize = model.tile * model.scale
            val plane = outSize * outSize
            val out = FloatArray(raw.size)
            for (i in 0 until plane) {
                out[i * 3] = raw[i]
                out[i * 3 + 1] = raw[plane + i]
                out[i * 3 + 2] = raw[2 * plane + i]
            }
            return out
        }
    }
}
