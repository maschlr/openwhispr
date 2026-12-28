package com.openwhispr.dictation

import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import java.io.File

/** A loaded Parakeet model. [decode] takes one window; its token times start at the window's first sample. */
internal interface ParakeetModel : AutoCloseable {
  class Decoded(val text: String, val tokens: List<ParakeetChunks.Token>)
  /** Splits a recording into the windows [decode] takes. [read] returns a window's samples. */
  fun windows(samples: Int, read: (ParakeetChunks.Window) -> FloatArray): List<ParakeetChunks.Window>
  fun decode(samples: FloatArray): Decoded
}

/** Parakeet v3 and Ribbon 1 on the CPU. */
internal class SherpaParakeetModel(directory: File) : ParakeetModel {
  private val recognizer = OfflineRecognizer(config = OfflineRecognizerConfig(modelConfig = OfflineModelConfig(
    transducer = OfflineTransducerModelConfig(
      encoder = File(directory, "encoder.int8.onnx").path,
      decoder = File(directory, "decoder.int8.onnx").path,
      joiner = File(directory, "joiner.int8.onnx").path),
    tokens = File(directory, "tokens.txt").path,
    modelType = "nemo_transducer", numThreads = 4, provider = "cpu")))

  override fun windows(samples: Int, read: (ParakeetChunks.Window) -> FloatArray) = ParakeetChunks.windows(samples)

  override fun decode(samples: FloatArray): ParakeetModel.Decoded {
    val stream = recognizer.createStream()
    try {
      stream.acceptWaveform(samples, ParakeetChunks.RATE)
      recognizer.decode(stream)
      val result = recognizer.getResult(stream)
      check(result.timestamps.size == result.tokens.size) { "The speech model returned incomplete word timing. Please try again." }
      return ParakeetModel.Decoded(result.text, result.tokens.indices.map { i ->
        val start = result.timestamps[i].toDouble()
        ParakeetChunks.Token(result.tokens[i], start, start + result.durations.getOrElse(i) { 0f })
      })
    } finally { stream.release() }
  }

  override fun close() = recognizer.release()
}
