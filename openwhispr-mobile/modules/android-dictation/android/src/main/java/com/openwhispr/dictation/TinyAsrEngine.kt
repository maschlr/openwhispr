package com.openwhispr.dictation

import android.content.Context
import android.os.SystemClock
import expo.modules.kotlin.Promise
import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.GZIPInputStream
import org.json.JSONArray

/** Telegram's TinyASR. The model is small enough to load for each recording and free after it. */
class TinyAsrEngine(private val context: Context) {
  companion object {
    /** Each model file knows its own languages. */
    private val MODEL_LANGUAGES = mapOf(
      "en-es-it-pt.tzf" to listOf("en", "es", "it", "pt"),
      "fr-de.tzf" to listOf("fr", "de"),
    )
    /** Language detection hears at most the first 30 s of speech; a minute holds that. */
    private const val DETECTION_SAMPLES = 60 * ParakeetChunks.RATE

    internal fun modelFor(language: String): String =
      MODEL_LANGUAGES.entries.firstOrNull { language in it.value }?.key
        ?: throw IllegalArgumentException("TinyASR does not support this language: $language")

    /** The unpacked copy of a verified `.gz` download, written beside it on first use. */
    internal fun unpacked(directory: File, name: String): File {
      val archive = File(directory, "$name.gz")
      require(archive.isFile) { "TinyASR model is not available. Please download it first from Models." }
      val file = File(directory, name)
      if (file.isFile && file.lastModified() >= archive.lastModified()) return file
      val partial = File(directory, "$name.part")
      GZIPInputStream(archive.inputStream()).use { input -> partial.outputStream().use { input.copyTo(it) } }
      check(partial.renameTo(file)) { "Could not unpack the TinyASR model." }
      return file
    }

    /** `[{"text":"Hello,","start":0.5,"end":0.9}, …]`; `join` marks a word written without a space before it. */
    internal fun appendWords(text: StringBuilder, json: String) {
      val words = JSONArray(json)
      for (index in 0 until words.length()) {
        val word = words.getJSONObject(index)
        if (text.isNotEmpty() && !word.optBoolean("join")) text.append(' ')
        text.append(word.getString("text"))
      }
    }
  }

  private val worker = Executors.newSingleThreadExecutor()
  private val generation = AtomicLong()

  /** [languages]: the codes the speech can be in; empty means any language the models know. */
  fun transcribe(input: File, directory: File, languages: List<String>, promise: Promise) {
    val job = generation.get()
    fun checkActive() = check(job == generation.get()) { "Dictation cancelled." }
    worker.execute {
      var converted: File? = null
      var handle = 0L
      try {
        checkActive()
        check(TinyAsr.supported) { "TinyASR needs a 64-bit ARM phone." }
        val started = SystemClock.elapsedRealtime()
        val decoded = AudioDecoder.decode(context, input) { job != generation.get() }
        converted = File(android.net.Uri.parse(decoded["uri"] as String).path!!)
        checkActive()
        val sampleCount = ((converted.length() - 44) / 2).toInt()
        val text = StringBuilder()
        RandomAccessFile(converted, "r").use { wav ->
          fun samples(start: Int, count: Int): FloatArray {
            val end = minOf(sampleCount, start + count)
            return ParakeetChunks.read(wav, ParakeetChunks.Window(start, end, start, end))
          }
          val vad = unpacked(directory, "silero_vad.onnx")
          val candidates = languages.ifEmpty { MODEL_LANGUAGES.values.flatten() }
          val language = candidates.singleOrNull()
            ?: TinyAsr.detect(unpacked(directory, "tinylid.bin").readBytes(), vad.readBytes(),
              samples(0, DETECTION_SAMPLES), candidates.joinToString(","))
            // No speech detected. The recognizer has its own speech detection, so silence still gives no text.
            ?: candidates.first()
          checkActive()
          handle = TinyAsr.open(unpacked(directory, modelFor(language)).path, vad.path, language)
          fun drain() {
            while (true) {
              checkActive()
              appendWords(text, (TinyAsr.next(handle) ?: return).decodeToString())
            }
          }
          for (start in 0 until sampleCount step ParakeetChunks.RATE) {
            TinyAsr.push(handle, samples(start, ParakeetChunks.RATE))
            drain()
          }
          TinyAsr.finish(handle)
          drain()
        }
        promise.resolve(mapOf("text" to text.toString().trim(),
          "duration" to sampleCount.toDouble() / ParakeetChunks.RATE,
          "processingMs" to SystemClock.elapsedRealtime() - started))
      } catch (error: Exception) { promise.reject("ERR_TINYASR", error.message, error) }
      finally {
        if (handle != 0L) TinyAsr.close(handle)
        converted?.delete()
      }
    }
  }

  fun cancel() { generation.incrementAndGet() }
  fun close() { cancel(); worker.shutdown() }
}
