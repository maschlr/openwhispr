package com.openwhispr.dictation

import android.content.Context
import android.os.Build
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.NpuCompatibilityChecker
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Parakeet v3 on the Pixel 10's TPU. The encoder is compiled for the Tensor G5 and runs on nothing
 * else; the small decoder and joint networks run on the CPU. */
internal class TensorParakeetModel(context: Context, directory: File) : ParakeetModel {
  companion object {
    const val ID = "parakeet-v3-tensor-g5"
    private const val ENCODER = "encoder_bfloat16_Google_Tensor_G5.tflite"
    val FILES = mapOf(
      ENCODER to 1_187_265_168L,
      "decoder.tflite" to 48_882_268L,
      "joint.tflite" to 21_022_492L,
      "vocab.txt" to 54_085L,
      "mel_filters.bin" to 131_584L,
    )
    private const val FRAMES = 1000
    private const val POSITIONS = 125
    private const val SECONDS_PER_POSITION = 0.08
    private const val HIDDEN = 640
    private const val STATE = 2 * 2 * HIDDEN
    private const val LEAD = ParakeetChunks.RATE / 5
    /** The encoder takes 10 s, and a second reading adds [LEAD]. */
    private const val MAX_SAMPLES = (FRAMES - 1) * LogMel.HOP - LEAD
    private const val MIN_SAMPLES = 11 * ParakeetChunks.RATE / 2

    fun supported(): Boolean = Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL == "Tensor G5"
  }

  private val npu = Environment.create(BuiltinNpuAcceleratorProvider(context, NpuCompatibilityChecker.GoogleTensor))
  private val encoder = CompiledModel.create(File(directory, ENCODER).path, CompiledModel.Options(Accelerator.NPU), npu)
  private val decoder = CompiledModel.create(File(directory, "decoder.tflite").path, CompiledModel.Options(Accelerator.CPU))
  private val joint = CompiledModel.create(File(directory, "joint.tflite").path, CompiledModel.Options(Accelerator.CPU))
  private val encoderIn = encoder.createInputBuffers()
  private val encoderOut = encoder.createOutputBuffers()
  private val decoderIn = decoder.createInputBuffers()
  private val decoderOut = decoder.createOutputBuffers()
  private val jointIn = joint.createInputBuffers()
  private val jointOut = joint.createOutputBuffers()
  private val vocabulary = File(directory, "vocab.txt").readText().split('\n')
  private val features = LogMel(ByteBuffer.wrap(File(directory, "mel_filters.bin").readBytes())
    .order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().let { filters -> FloatArray(filters.remaining()).also(filters::get) })

  /** A short window that starts in the middle of a sentence often loses words, so cut at pauses. */
  override fun windows(samples: Int, read: (ParakeetChunks.Window) -> FloatArray) =
    ParakeetChunks.pauseWindows(samples, MIN_SAMPLES, MAX_SAMPLES, read)

  /** The model sometimes skips a whole phrase. The same window after a little silence brings it back. */
  override fun decode(samples: FloatArray): ParakeetModel.Decoded {
    val tokens = read(samples)
    if (!MissedSpeech.found(samples, tokens)) return ParakeetModel.Decoded(ParakeetChunks.text(tokens), tokens)
    val lead = LEAD.toDouble() / ParakeetChunks.RATE
    val again = read(FloatArray(LEAD) + samples)
      .map { it.copy(start = maxOf(0.0, it.start - lead), end = maxOf(0.0, it.end - lead)) }
    val best = if (again.size > tokens.size) again else tokens
    return ParakeetModel.Decoded(ParakeetChunks.text(best), best)
  }

  private fun read(samples: FloatArray): List<ParakeetChunks.Token> {
    val input = FloatArray(FRAMES * LogMel.MELS)
    val frames = features.compute(samples, input)
    // Too short to hold a word, and to normalise.
    if (frames < 2) return emptyList()
    encoderIn[0].writeFloat(input)
    encoderIn[1].writeInt(IntArray(FRAMES) { if (it < frames) 1 else 0 })
    encoder.run(encoderIn, encoderOut)
    val encoded = encoderOut[0].readFloat()

    var prediction = FloatArray(HIDDEN)
    var state = FloatArray(STATE)
    fun predict(token: Int) {
      decoderIn[0].writeInt(intArrayOf(token))
      decoderIn[1].writeFloat(state)
      decoder.run(decoderIn, decoderOut)
      val output = decoderOut[0].readFloat()
      prediction = output.copyOfRange(0, HIDDEN)
      state = output.copyOfRange(HIDDEN, HIDDEN + STATE)
    }
    predict(TdtSearch.BLANK)
    return TdtSearch.run(minOf(LogMel.encoderPositions(frames), POSITIONS), ::predict) { position ->
      jointIn[0].writeFloat(encoded.copyOfRange(position * HIDDEN, (position + 1) * HIDDEN))
      jointIn[1].writeFloat(prediction)
      joint.run(jointIn, jointOut)
      val (token, duration) = jointOut[0].readInt()
      TdtSearch.Step(token, duration)
    }.map {
      ParakeetChunks.Token(vocabulary[it.token], it.position * SECONDS_PER_POSITION,
        (it.position + it.duration) * SECONDS_PER_POSITION)
    }
  }

  override fun close() {
    (encoderIn + encoderOut + decoderIn + decoderOut + jointIn + jointOut).forEach { it.close() }
    listOf(encoder, decoder, joint).forEach { it.close() }
    npu.close()
  }
}
