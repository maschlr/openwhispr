# TinyASR on Android

`tinyasr` is Telegram's small speech model, an optional choice for dictation and uploads. It is never the default, and meetings do not use it.

- Runtime: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) at commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, Apache-2.0. Do not take the crate from crates.io: version 0.1.0 there is GPL-3.0. `scripts/build-android-speech.py` fetches the source folders of that commit, compiles them for ARM64 and links our own bridge (`src/main/cpp/tinyasr_jni.c`). The library is Rust without dependencies.
- Build: install Rust 1.85 or newer and run `rustup target add aarch64-linux-android`. An EAS build machine needs the same; the `eas-build-pre-install` script does not install it yet.
- Model: `TelegramMessenger/TinyASR` on Hugging Face, revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, Apache-2.0. The download is 70 MB: `en-es-it-pt`, `fr-de`, the language detector `tinylid`, and Silero VAD. Hashes are in `src/android/tinyAsrModels.ts`. `TinyAsrEngine` unpacks the files on first use.
- Languages: English, Spanish, Italian, Portuguese, French and German. The model needs exactly one language per recording. With one language set, it uses that one. With several, or with auto-detect, `tinylid` picks one from the first 30 seconds of speech, so a recording that changes language is transcribed in the first one. On auto-detect, speech in any other language becomes wrong text.
- The engine loads the model for each recording and frees it after, so nothing stays in memory between dictations.
- `SpeechRuntimeTest.tinyAsrDetectsTheSpokenLanguage` checks the engine and the language choice on a phone.
