package com.openwhispr.dictation

/** src/main/cpp/tinyasr_jni.c. Call everything for one handle from one thread. */
internal object TinyAsr {
  /** False on a phone without the arm64 library. */
  val supported: Boolean by lazy { runCatching { System.loadLibrary("tinyasr-jni") }.isSuccess }

  external fun detect(model: ByteArray, vad: ByteArray, audio: FloatArray, candidates: String): String?
  external fun open(model: String, vad: String, language: String): Long
  external fun push(handle: Long, audio: FloatArray)
  external fun finish(handle: Long)
  external fun next(handle: Long): ByteArray?
  external fun close(handle: Long)
}
