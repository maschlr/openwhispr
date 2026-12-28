package com.openwhispr.dictation

import org.junit.Assert.*
import org.junit.Test

class TdtSearchTest {
  private fun run(positions: Int, vararg steps: TdtSearch.Step): Pair<List<TdtSearch.Emission>, List<Int>> {
    val visited = mutableListOf<Int>()
    val remaining = steps.iterator()
    val emissions = TdtSearch.run(positions, onToken = {}) { position ->
      visited.add(position)
      remaining.next()
    }
    return emissions to visited
  }

  @Test fun durationsMoveTheSearchAndTimeTheTokens() {
    val (emissions, visited) = run(7, TdtSearch.Step(5, 0), TdtSearch.Step(6, 2),
      TdtSearch.Step(TdtSearch.BLANK, 3), TdtSearch.Step(7, 4))
    assertEquals(listOf(0, 0, 2, 5), visited)
    assertEquals(listOf(TdtSearch.Emission(5, 0, 0), TdtSearch.Emission(6, 0, 2), TdtSearch.Emission(7, 5, 4)), emissions)
  }

  @Test fun aBlankWithoutDurationStillMovesOn() {
    val blank = TdtSearch.Step(TdtSearch.BLANK, 0)
    val (emissions, visited) = run(3, blank, blank, blank)
    assertEquals(listOf(0, 1, 2), visited)
    assertTrue(emissions.isEmpty())
  }

  @Test fun aModelThatNeverMovesOnCannotLoopForever() {
    val emissions = TdtSearch.run(4, onToken = {}) { TdtSearch.Step(1, 0) }
    assertEquals(40, emissions.size)
    assertEquals(3, emissions.last().position)
  }

  @Test fun everyTokenButNoBlankReachesThePredictor() {
    val predicted = mutableListOf<Int>()
    val steps = listOf(TdtSearch.Step(8, 1), TdtSearch.Step(TdtSearch.BLANK, 1), TdtSearch.Step(9, 1))
    TdtSearch.run(3, predicted::add) { steps[it] }
    assertEquals(listOf(8, 9), predicted)
  }
}
