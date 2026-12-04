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
 * Runs the stabilization flow network ([StabModel], SpyNet) with LiteRT's CompiledModel API,
 * trying NPU -> GPU -> GPU with CPU -> CPU like the other AI wrappers; each candidate must pass
 * a test inference first, so [backend] is where the model really runs. All LiteRT calls stay on
 * one private thread so the GPU accelerator never touches the GL contexts used by the pipeline.
 *
 * [flow] takes two frames as float32 NHWC RGB in 0..1, rows top to bottom, sized
 * [StabModel.inputWidth] x [StabModel.inputHeight], and returns the flow between them in the
 * same layout: [StabModel.inputWidth] * [StabModel.inputHeight] * 2 values (dx, dy) in pixel
 * units at network resolution, dy positive downward (image space).
 *
 * Buffers are created BY NAME from the model's `serving_default` signature (img0, img1,
 * output_0): in the converted file the raw tensor order is img1 first, img0 second, so
 * positional buffers would silently feed the frames swapped and reverse the flow.
 */
class AiFlowEstimator private constructor(
    val model: StabModel,
    private val executor: ExecutorService,
    private val env: Environment,
    private val compiled: CompiledModel,
    private val inputs: Map<String, TensorBuffer>,
    private val outputs: Map<String, TensorBuffer>,
    val backend: AiBackend,
) : AutoCloseable {

    val width get() = model.inputWidth
    val height get() = model.inputHeight

    /** Estimates the flow from frame [a] to frame [b] (layout: see the class doc). */
    fun flow(a: FloatArray, b: FloatArray): FloatArray = onThread { runOnce(compiled, inputs, outputs, a, b) }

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
        private const val TAG = "AiFlowEstimator"
        private const val SIGNATURE = "serving_default"
        private const val INPUT_A = "img0"
        private const val INPUT_B = "img1"
        private const val OUTPUT_FLOW = "output_0"

        fun create(context: Context, model: StabModel, file: File, onStage: (AiBackend) -> Unit = {}): AiFlowEstimator {
            val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "litert-spynet") }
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
            model: StabModel,
            file: File,
            executor: ExecutorService,
            onStage: (AiBackend) -> Unit,
        ): AiFlowEstimator {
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
            val pixels = model.inputWidth * model.inputHeight * 3
            val probeA = FloatArray(pixels) { (it % 97) / 96f }
            val probeB = FloatArray(probeA.size) { probeA[(it + 3 * 4) % probeA.size] }
            var lastError: Throwable? = null
            for (backend in attempts) {
                onStage(backend)
                var compiled: CompiledModel? = null
                var ins: Map<String, TensorBuffer> = emptyMap()
                var outs: Map<String, TensorBuffer> = emptyMap()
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
                    // By name, never by position: the file's tensor order is img1, img0.
                    ins = mapOf(
                        INPUT_A to cm.createInputBuffer(INPUT_A, SIGNATURE),
                        INPUT_B to cm.createInputBuffer(INPUT_B, SIGNATURE),
                    )
                    outs = mapOf(OUTPUT_FLOW to cm.createOutputBuffer(OUTPUT_FLOW, SIGNATURE))
                    val result = runOnce(cm, ins, outs, probeA, probeB)
                    check(result.size == model.inputWidth * model.inputHeight * 2) { "Unexpected output size ${result.size}" }
                    check(result.all { it.isFinite() }) { "Non-finite output" }
                    Log.i(TAG, "${model.name} running on $backend (${android.os.SystemClock.elapsedRealtime() - started} ms incl. test run)")
                    return AiFlowEstimator(model, executor, env, cm, ins, outs, backend)
                } catch (t: Throwable) {
                    Log.w(TAG, "${model.name} on $backend failed: ${t.message}")
                    lastError = t
                    ins.values.forEach { runCatching { it.close() } }
                    outs.values.forEach { runCatching { it.close() } }
                    runCatching { compiled?.close() }
                }
            }
            runCatching { env.close() }
            throw IllegalStateException("Could not run ${model.displayName} on this device: ${lastError?.message}", lastError)
        }

        private fun runOnce(
            compiled: CompiledModel,
            inputs: Map<String, TensorBuffer>,
            outputs: Map<String, TensorBuffer>,
            a: FloatArray,
            b: FloatArray,
        ): FloatArray {
            inputs.getValue(INPUT_A).writeFloat(a)
            inputs.getValue(INPUT_B).writeFloat(b)
            compiled.run(inputs, outputs, SIGNATURE)
            return outputs.getValue(OUTPUT_FLOW).readFloat()
        }
    }
}
