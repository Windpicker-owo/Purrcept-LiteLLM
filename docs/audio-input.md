# Native audio input

The adapter maps Core `AudioBlock(AudioBytes(...))` to a LiteLLM `input_audio`
content block containing base64-encoded data and `format="wav"` or `format="mp3"`.
The bytes remain structured media; they are never appended to ordinary message text.
An optional description becomes an adjacent text block.

Model and proxy support must be verified separately with a known-content recording.
The adapter does not transcribe, resample, or silently replace unsupported audio.
Provider rejection follows the normal model error path. Runtime applications should
also enforce `supports_audio` and duration/resource limits before submitting a request.
