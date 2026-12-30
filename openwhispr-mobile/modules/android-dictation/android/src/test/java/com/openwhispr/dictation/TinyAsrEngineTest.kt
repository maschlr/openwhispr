package com.openwhispr.dictation

import java.io.File
import java.util.zip.GZIPOutputStream
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class TinyAsrEngineTest {
  @get:Rule val folder = TemporaryFolder()

  private fun download(content: String, modified: Long) = File(folder.root, "model.gz").apply {
    GZIPOutputStream(outputStream()).use { it.write(content.toByteArray()) }
    setLastModified(modified)
  }

  @Test fun picksTheModelThatKnowsTheLanguage() {
    assertEquals("en-es-it-pt.tzf", TinyAsrEngine.modelFor("en"))
    assertEquals("fr-de.tzf", TinyAsrEngine.modelFor("de"))
    assertThrows(IllegalArgumentException::class.java) { TinyAsrEngine.modelFor("ru") }
  }

  @Test fun unpacksOnceAndAgainAfterANewDownload() {
    download("first", 1_000_000)
    val file = TinyAsrEngine.unpacked(folder.root, "model")
    assertEquals("first", file.readText())
    file.writeText("kept")
    assertEquals("kept", TinyAsrEngine.unpacked(folder.root, "model").readText())
    download("second", file.lastModified() + 10_000)
    assertEquals("second", TinyAsrEngine.unpacked(folder.root, "model").readText())
    assertFalse(File(folder.root, "model.part").exists())
  }

  @Test fun asksForTheDownloadWhenAFileIsMissing() {
    val error = assertThrows(IllegalArgumentException::class.java) { TinyAsrEngine.unpacked(folder.root, "model") }
    assertTrue(error.message!!.contains("download"))
  }
}
