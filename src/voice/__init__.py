"""Voice subsystem boundary (Silero VAD v5 + EN/HI STT + Piper/SAPI5 TTS)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VoicePipelineConfig:
    vad_sample_rate: int = 16000
    vad_chunk_samples: int = 512
    vad_context_samples: int = 64
    en_stt_engine: str = "faster_whisper_tiny_int8"
    hi_stt_engine: str = "vosk_small_hi_0.22"
    hinglish_stt_fallback: str = "free_online"
    en_tts_engine: str = "piper_en_lessac_medium"
