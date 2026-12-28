package com.openwhispr.dictation

import android.content.Context
import android.os.SystemClock
import expo.modules.kotlin.Promise
import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/** Owns the loaded model on one worker. Cancellation discards results; it never frees a
 * model while native inference is using it. Model downloads are verified by the caller. */
class ParakeetEngine(
  private val context: Context,
  /** Windows decoded so far of a recording's total; a meeting's note shows "Part 3 of 8". */
  private val onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
) {
  companion object {
    internal val EXPECTED_MODEL_FILES: Map<String, Map<String, Long>> = mapOf(
      "parakeet-v3" to mapOf(
        "encoder.int8.onnx" to 652_184_281L,
        "decoder.int8.onnx" to 11_845_275L,
        "joiner.int8.onnx" to 6_355_277L,
        "tokens.txt" to 93_939L,
      ),
      "openwhispr-ribbon-1" to mapOf(
        "encoder.int8.onnx" to 653_577_505L,
        "decoder.int8.onnx" to 11_921_134L,
        "joiner.int8.onnx" to 6_393_839L,
        "tokens.txt" to 93_982L,
      ),
      TensorParakeetModel.ID to TensorParakeetModel.FILES,
    )
  }

  private val worker = Executors.newSingleThreadExecutor()
  private val generation = AtomicLong()
  private var model: ParakeetModel? = null
  private var loadedDirectory: String? = null

  fun transcribe(input: File, directory: File, promise: Promise) {
    val job = generation.get()
    worker.execute {
      var converted: File? = null
      try {
        check(job == generation.get()) { "Dictation cancelled." }
        val started = SystemClock.elapsedRealtime()
        val pcm = AudioDecoder.decode(context, input) { job != generation.get() }
        converted = File(android.net.Uri.parse(pcm["uri"] as String).path!!)
        check(job == generation.get()) { "Dictation cancelled." }
        val label = if (directory.name == "openwhispr-ribbon-1") "Ribbon 1" else "Parakeet"
        if (model == null || loadedDirectory != directory.path) {
          releaseNow()
          val expected = EXPECTED_MODEL_FILES[directory.name]
            ?: throw IllegalArgumentException("Unsupported speech model directory: ${directory.name}")
          expected.forEach { (name, size) -> require(File(directory, name).length() == size) {
            "$label model is not available. Please download it first from Models."
          } }
          model = if (directory.name == TensorParakeetModel.ID) TensorParakeetModel(context, directory)
            else SherpaParakeetModel(directory)
          loadedDirectory = directory.path
        }
        check(job == generation.get()) { "Dictation cancelled." }
        val engine = requireNotNull(model)
        val sampleCount = ((converted.length() - 44) / 2).toInt()
        val tokens = mutableListOf<ParakeetChunks.Token>()
        val texts = mutableListOf<String>()
        RandomAccessFile(converted, "r").use { wav ->
          val windows = engine.windows(sampleCount) { ParakeetChunks.read(wav, it) }
          onProgress(0, windows.size)
          for ((index, window) in windows.withIndex()) {
            check(job == generation.get()) { "Dictation cancelled." }
            if (index > 0) onProgress(index, windows.size)
            val audio = ParakeetChunks.trimSilence(ParakeetChunks.read(wav, window))
            if (audio.samples.isEmpty()) continue
            val decoded = engine.decode(audio.samples)
            check(job == generation.get()) { "Dictation cancelled." }
            val offset = (window.start + audio.offset).toDouble() / ParakeetChunks.RATE
            val chunkTokens = decoded.tokens.map { it.copy(start = offset + it.start, end = offset + it.end) }
            val owned = if (window.hasContext) ParakeetChunks.ownedTokens(chunkTokens, window) else chunkTokens
            tokens.addAll(owned)
            texts.add(if (window.hasContext) ParakeetChunks.text(owned) else decoded.text.trim())
          }
          onProgress(windows.size, windows.size)
        }
        promise.resolve(mapOf("text" to texts.filter { it.isNotBlank() }.joinToString(" "),
          "duration" to sampleCount.toDouble() / ParakeetChunks.RATE,
          "processingMs" to SystemClock.elapsedRealtime() - started,
          "tokenTimings" to tokens.map { mapOf("token" to it.text, "startTime" to it.start, "endTime" to it.end) }))
      } catch (error: Exception) { promise.reject("ERR_PARAKEET", error.message, error) }
      finally { converted?.delete() }
    }
  }

  fun cancel() { generation.incrementAndGet() }
  fun release(promise: Promise) { worker.execute { releaseNow(); promise.resolve(null) } }
  private fun releaseNow() { model?.close(); model = null; loadedDirectory = null }
  fun close() { cancel(); worker.execute { releaseNow() }; worker.shutdown() }
}
