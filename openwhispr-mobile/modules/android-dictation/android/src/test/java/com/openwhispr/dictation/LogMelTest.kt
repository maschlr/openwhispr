package com.openwhispr.dictation

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.sqrt

class LogMelTest {
  private val bins = LogMel.N_FFT / 2 + 1
  /** Band m hears FFT bin m only. */
  private val features = LogMel(FloatArray(LogMel.MELS * bins).also { for (m in 0 until LogMel.MELS) it[m * bins + m] = 1f })

  @Test fun bandsAreNormalisedOverTheSpokenFramesAndPaddingStaysZero() {
    val samples = FloatArray(16000) { (sin(2 * PI * 1000 * it / 16000) * it / 16000).toFloat() }
    val out = FloatArray(200 * LogMel.MELS)
    val valid = features.compute(samples, out)
    assertEquals(100, valid)
    val band = (0 until valid).map { out[it * LogMel.MELS + 32].toDouble() }
    assertEquals(0.0, band.average(), 1e-4)
    assertEquals(1.0, sqrt(band.sumOf { it * it } / (valid - 1)), 1e-3)
    // The tone (bin 32) gets louder.
    assertTrue(band.last() > band[10])
    assertTrue((valid * LogMel.MELS until out.size).all { out[it] == 0f })
  }

  @Test fun encoderPositionsFollowTheThreeHalvings() {
    assertEquals(125, LogMel.encoderPositions(999))
    assertEquals(13, LogMel.encoderPositions(100))
    assertEquals(1, LogMel.encoderPositions(1))
  }
}
