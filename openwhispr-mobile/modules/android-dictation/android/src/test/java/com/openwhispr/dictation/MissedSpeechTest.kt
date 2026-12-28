package com.openwhispr.dictation

import org.junit.Assert.*
import org.junit.Test

class MissedSpeechTest {
  /** Speech from 0 to 4 s and 6 to 10 s, with a pause between. */
  private val samples = FloatArray(10 * 16000) { if (it / 16000 in 4..5) 0f else if (it % 2 == 0) 0.2f else -0.2f }
  private fun words(vararg seconds: Pair<Double, Double>) = seconds.map { ParakeetChunks.Token("▁word", it.first, it.second) }

  @Test fun aPauseIsNotMissedSpeech() {
    assertFalse(MissedSpeech.found(samples, words(0.2 to 2.0, 2.3 to 3.9, 6.1 to 9.8)))
  }

  @Test fun speechWithoutWordsIsMissedAtTheStartTheMiddleAndTheEnd() {
    assertTrue(MissedSpeech.found(samples, words(1.0 to 3.9, 6.1 to 9.8)))
    assertTrue(MissedSpeech.found(samples, words(0.2 to 3.9, 7.0 to 9.8)))
    assertTrue(MissedSpeech.found(samples, words(0.2 to 3.9, 6.1 to 9.0)))
    assertTrue(MissedSpeech.found(samples, emptyList()))
  }

  @Test fun silenceAndTinyRecordingsMissNothing() {
    assertFalse(MissedSpeech.found(FloatArray(16000), emptyList()))
    assertFalse(MissedSpeech.found(FloatArray(100) { 0.2f }, emptyList()))
  }
}
