package com.openwhispr.dictation

import kotlin.math.abs

/** Finds speech the model returned no words for. */
internal object MissedSpeech {
  private const val FRAME = ParakeetChunks.RATE / 10
  private const val MISSED_FRAMES = 6

  /** True when at least 0.6 s between two words, or at an edge, is as loud as the speech around it. */
  fun found(samples: FloatArray, tokens: List<ParakeetChunks.Token>): Boolean {
    val levels = (0..samples.size - FRAME step FRAME).map { from ->
      (from until from + FRAME).sumOf { abs(samples[it]).toDouble() } / FRAME
    }
    if (levels.isEmpty()) return false
    val speech = levels.sorted()[levels.size * 7 / 10] * 0.3
    if (speech == 0.0) return false
    var heardUntil = 0
    val nextWords = tokens.map { frame(it.start) to frame(it.end) } + (levels.size to levels.size)
    for ((start, end) in nextWords) {
      if ((heardUntil until minOf(start, levels.size)).count { levels[it] > speech } >= MISSED_FRAMES) return true
      heardUntil = maxOf(heardUntil, end)
    }
    return false
  }

  private fun frame(seconds: Double) = (seconds * ParakeetChunks.RATE / FRAME).toInt()
}
