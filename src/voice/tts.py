"""Speech Synthesis service (Piper EN primary, Windows SAPI5 fallback, interruptible)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

from src.config.runtime_paths import get_runtime_paths
from src.voice.audio_io import AudioPlaybackService, PlaybackResult


@dataclass(frozen=True)
class TTSResult:
    status: str  # ok | unsupported_language | interrupted | error
    engine: str
    language: str
    output_wav: str
    audio_bytes: int
    latency_s: float
    note: str = ""
    playback_status: str = "not_played"  # played | interrupted | not_played | device_unavailable | error
    playback_device: str = ""
    playback_duration_s: float = 0.0


class SpeechSynthesisService:
    """Synthesizes English speech locally; reports unsupported local Hindi/Hinglish neural TTS honestly."""

    def __init__(
        self,
        piper_exe: Optional[str] = None,
        piper_en_model: Optional[str] = None,
        rate: float = 1.0,
        volume: float = 1.0,
        playback_device_id: int = 0,
    ) -> None:
        rp = get_runtime_paths()
        self.piper_exe = piper_exe or rp.get("piper_exe")
        self.piper_en_model = piper_en_model or rp.get("piper_en_model")
        self.rate = rate
        self.volume = volume
        self._stop_event = threading.Event()
        self._active_proc: Optional[subprocess.Popen[bytes]] = None
        self._lock = threading.Lock()
        self.playback = AudioPlaybackService(device_id=playback_device_id)

    def stop_playback(self) -> bool:
        """Immediately interrupts active TTS synthesis/playback (barge-in)."""
        self._stop_event.set()
        stopped_audio = self.playback.stop_playback()
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                self._active_proc.terminate()
                return True
        return stopped_audio

    def play_wav(
        self,
        wav_path: str,
        device_id: Optional[int] = None,
        expected_generation: Optional[int] = None,
    ) -> PlaybackResult:
        return self.playback.play_wav(
            wav_path=wav_path,
            device_id=device_id,
            expected_generation=expected_generation,
        )

    def synthesize(
        self,
        text: str,
        output_wav: str,
        language: str = "en",
        use_sapi5_fallback: bool = False,
        play_audio: bool = False,
        playback_device_id: Optional[int] = None,
        expected_generation: Optional[int] = None,
    ) -> TTSResult:
        if not text or not text.strip():
            raise ValueError("TTS text cannot be empty")
        lang = language.lower().strip()
        if lang in ("hi", "hinglish"):
            # Honest reporting: Piper HI crashed (0xC0000409), Sherpa 2.0.4 lacks Devanagari frontend, Kokoro 13-14x RTF
            return TTSResult(
                status="unsupported_language",
                engine="none",
                language=lang,
                output_wav="",
                audio_bytes=0,
                latency_s=0.0,
                note="Local neural Hindi/Hinglish TTS unavailable on this CPU host (Piper HI crashed; Sherpa lacks Devanagari frontend; Kokoro too slow).",
            )

        self._stop_event.clear()
        os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
        t0 = time.perf_counter()

        if not use_sapi5_fallback and os.path.isfile(self.piper_exe) and os.path.isfile(self.piper_en_model):
            length_scale = str(round(1.0 / max(0.5, min(2.0, self.rate)), 2))
            proc = subprocess.Popen(
                [self.piper_exe, "--model", self.piper_en_model, "--length_scale", length_scale, "--output_file", output_wav],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with self._lock:
                self._active_proc = proc
            try:
                _, stderr_b = proc.communicate(input=text.strip().encode("utf-8"), timeout=30.0)
            finally:
                with self._lock:
                    self._active_proc = None

            if self._stop_event.is_set():
                return TTSResult("interrupted", "piper_en", lang, output_wav, 0, round(time.perf_counter() - t0, 3), "Interrupted by barge-in")
            if proc.returncode == 0 and os.path.isfile(output_wav):
                audio_bytes = os.path.getsize(output_wav)
                pb_status, pb_dev, pb_dur = "not_played", "", 0.0
                if play_audio:
                    pb = self.play_wav(output_wav, device_id=playback_device_id, expected_generation=expected_generation)
                    pb_status, pb_dev, pb_dur = pb.status, pb.device_name, pb.duration_s
                return TTSResult(
                    status="interrupted" if pb_status == "interrupted" else "ok",
                    engine="piper_en_lessac_medium",
                    language=lang,
                    output_wav=output_wav,
                    audio_bytes=audio_bytes,
                    latency_s=round(time.perf_counter() - t0, 3),
                    playback_status=pb_status,
                    playback_device=pb_dev,
                    playback_duration_s=pb_dur,
                )
            # Fall back to Windows SAPI5 if Piper fails
            return self._synthesize_sapi5(text, output_wav, lang, t0, play_audio, playback_device_id, expected_generation)

        return self._synthesize_sapi5(text, output_wav, lang, t0, play_audio, playback_device_id, expected_generation)

    def _synthesize_sapi5(
        self,
        text: str,
        output_wav: str,
        lang: str,
        t0: float,
        play_audio: bool = False,
        playback_device_id: Optional[int] = None,
        expected_generation: Optional[int] = None,
    ) -> TTSResult:
        safe_txt = text.replace("'", " ").replace("\n", " ").strip()
        rate_int = max(-10, min(10, int(round((self.rate - 1.0) * 5))))
        vol_int = max(0, min(100, int(round(self.volume * 100))))
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {rate_int}; $s.Volume = {vol_int}; "
            f"$s.SetOutputToWaveFile('{output_wav}'); "
            f"$s.Speak('{safe_txt}'); $s.Dispose()"
        )
        p = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=30.0)
        if p.returncode != 0 or not os.path.isfile(output_wav):
            return TTSResult("error", "windows_sapi5", lang, output_wav, 0, round(time.perf_counter() - t0, 3), p.stderr.strip())
        pb_status, pb_dev, pb_dur = "not_played", "", 0.0
        if play_audio:
            pb = self.play_wav(output_wav, device_id=playback_device_id, expected_generation=expected_generation)
            pb_status, pb_dev, pb_dur = pb.status, pb.device_name, pb.duration_s
        return TTSResult(
            status="interrupted" if pb_status == "interrupted" else "ok",
            engine="windows_sapi5",
            language=lang,
            output_wav=output_wav,
            audio_bytes=os.path.getsize(output_wav),
            latency_s=round(time.perf_counter() - t0, 3),
            playback_status=pb_status,
            playback_device=pb_dev,
            playback_duration_s=pb_dur,
        )
