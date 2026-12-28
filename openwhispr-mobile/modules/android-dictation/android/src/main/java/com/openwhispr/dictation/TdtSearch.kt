package com.openwhispr.dictation

/** Greedy search of a token-and-duration transducer: each step names a token and how many encoder
 * positions it lasts. */
internal object TdtSearch {
  const val BLANK = 8192
  private const val MAX_TOKENS_PER_POSITION = 10
  data class Step(val token: Int, val duration: Int)
  data class Emission(val token: Int, val position: Int, val duration: Int)

  fun run(positions: Int, onToken: (Int) -> Unit, step: (position: Int) -> Step): List<Emission> {
    val emissions = mutableListOf<Emission>()
    var position = 0
    var tokensHere = 0
    while (position < positions) {
      val (token, duration) = step(position)
      if (token != BLANK) {
        emissions.add(Emission(token, position, duration))
        onToken(token)
        tokensHere++
      }
      // A blank, or too many tokens at one position, always moves on, so the search ends.
      val advance = if (token == BLANK || tokensHere >= MAX_TOKENS_PER_POSITION) maxOf(1, duration) else duration
      if (advance > 0) tokensHere = 0
      position += advance
    }
    return emissions
  }
}
