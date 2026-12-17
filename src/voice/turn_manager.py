"""Voice conversation turn manager with Silero VAD, STT, Speaker ID, CentralBrain, TTS & barge-in."""

from __future__ import annotations

import os
import threading
import time
import wave
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.brain.central_brain import CentralBrain
from src.config.scratch import create_scratch_file
from src.integrations.online_providers import CloudConsent
from src.voice.audio_io import AudioCaptureBackend, MicrophoneCaptureService
from src.voice.speaker import SpeakerIdentificationService, SpeakerMatchResult
from src.voice.stt import STTResult, SpeechRecognitionService
from src.voice.tts import SpeechSynthesisService, TTSResult
from src.voice.vad import VADResult, VoiceActivityService


class TurnState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


@dataclass(frozen=True)
class VoiceTurnResult:
    state: TurnState
    vad: VADResult
    stt: Optional[STTResult]
    speaker_estimate: Optional[SpeakerMatchResult]
    brain_reply: str
    execution_target: str
    tts: Optional[TTSResult]
    total_e2e_s: float


class VoiceService:
    """Orchestrates VAD -> optional Speaker ID -> STT -> CentralBrain -> TTS with barge-in."""

    def __init__(
        self,
        brain: CentralBrain,
        vad_service: Optional[VoiceActivityService] = None,
        stt_service: Optional[SpeechRecognitionService] = None,
        speaker_service: Optional[SpeakerIdentificationService] = None,
        tts_service: Optional[SpeechSynthesisService] = None,
        mic_backend: Optional[AudioCaptureBackend] = None,
    ) -> None:
        self.brain = brain
        self.vad = vad_service or VoiceActivityService()
        self.stt = stt_service or SpeechRecognitionService()
        self.speaker = speaker_service or SpeakerIdentificationService()
        self.tts = tts_service or SpeechSynthesisService()
        self.mic = MicrophoneCaptureService(backend=mic_backend)
        self.state = TurnState.IDLE
        self._barge_in_event = threading.Event()
        self._gen_lock = threading.Lock()
        self._generation_id = 0
        self._active_turn_owner: Optional[str] = None

    def barge_in(self, actor_user_id: Optional[str] = None, actor_is_admin: bool = False) -> int:
        """Stops active TTS synthesis/playback immediately and increments generation ID."""
        if (
            actor_user_id is not None
            and self._active_turn_owner is not None
            and self._active_turn_owner != actor_user_id
            and not actor_is_admin
        ):
            raise PermissionError(f"Only active turn owner '{self._active_turn_owner}' or admin can interrupt")
        with self._gen_lock:
            self._generation_id += 1
            new_gen = self._generation_id
        self._barge_in_event.set()
        self.tts.stop_playback()
        self.state = TurnState.INTERRUPTED
        return new_gen

    def shutdown(self, actor_user_id: Optional[str] = None, actor_is_admin: bool = False) -> None:
        self.mic.immediate_shutdown(actor_user_id=actor_user_id, actor_is_admin=actor_is_admin)
        self.barge_in(actor_user_id=actor_user_id, actor_is_admin=actor_is_admin)
        self._active_turn_owner = None
        self.state = TurnState.IDLE

    def capture_and_process_turn(
        self,
        user_id: str,
        conversation_id: str,
        language: str = "en",
        enable_speaker_id: bool = False,
        synthesize_reply: bool = True,
        play_audio: bool = False,
        playback_device_id: Optional[int] = None,
        cloud_consent: Optional[CloudConsent] = None,
        available_override_gib: Optional[float] = None,
    ) -> VoiceTurnResult:
        """Assembles captured PCM from MicrophoneCaptureService into temp WAV and runs full turn."""
        st = self.mic.get_status()
        pcm = self.mic.drain_pcm(actor_user_id=user_id)
        if not pcm:
            raise ValueError("No captured PCM audio available for user turn")
        tmp_wav = create_scratch_file(suffix=".wav", prefix="tl_mic_turn_")
        try:
            with wave.open(tmp_wav, "wb") as wf:
                wf.setnchannels(st.channels)
                wf.setsampwidth(2)
                wf.setframerate(st.sample_rate)
                wf.writeframes(pcm)
            return self.process_audio_turn(
                user_id=user_id,
                conversation_id=conversation_id,
                wav_path=tmp_wav,
                language=language,
                enable_speaker_id=enable_speaker_id,
                synthesize_reply=synthesize_reply,
                play_audio=play_audio,
                playback_device_id=playback_device_id,
                cloud_consent=cloud_consent,
                available_override_gib=available_override_gib,
            )
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    def process_audio_turn(
        self,
        user_id: str,
        conversation_id: str,
        wav_path: str,
        language: str = "en",
        enable_speaker_id: bool = False,
        synthesize_reply: bool = True,
        play_audio: bool = False,
        playback_device_id: Optional[int] = None,
        output_tts_wav: Optional[str] = None,
        cloud_consent: Optional[CloudConsent] = None,
        available_override_gib: Optional[float] = None,
    ) -> VoiceTurnResult:
        with self._gen_lock:
            self._generation_id += 1
            my_gen = self._generation_id
        self._active_turn_owner = user_id
        self._barge_in_event.clear()
        self.state = TurnState.LISTENING
        t0 = time.perf_counter()

        vad_res = self.vad.detect_speech(wav_path)
        if not vad_res.speech_detected:
            self.state = TurnState.IDLE
            return VoiceTurnResult(
                state=self.state,
                vad=vad_res,
                stt=None,
                speaker_estimate=None,
                brain_reply="",
                execution_target="no_speech",
                tts=None,
                total_e2e_s=round(time.perf_counter() - t0, 3),
            )

        spk_res: Optional[SpeakerMatchResult] = None
        if enable_speaker_id:
            spk_res = self.speaker.identify_speaker(wav_path)

        self.state = TurnState.TRANSCRIBING
        stt_res = self.stt.transcribe(wav_path, language=language)
        if not stt_res.text.strip():
            self.state = TurnState.IDLE
            return VoiceTurnResult(
                state=self.state,
                vad=vad_res,
                stt=stt_res,
                speaker_estimate=spk_res,
                brain_reply="",
                execution_target="empty_transcript",
                tts=None,
                total_e2e_s=round(time.perf_counter() - t0, 3),
            )

        if self._barge_in_event.is_set():
            return VoiceTurnResult(TurnState.INTERRUPTED, vad_res, stt_res, spk_res, "", "interrupted", None, round(time.perf_counter() - t0, 3))

        self.state = TurnState.THINKING
        brain_out = self.brain.submit_message(
            user_id=user_id,
            conversation_id=conversation_id,
            message=stt_res.text,
            language=language if language in ("en", "hi", "hinglish") else "en",
            cloud_consent=cloud_consent,
            available_override_gib=available_override_gib,
        )
        reply = str(brain_out.get("reply", ""))

        tts_res: Optional[TTSResult] = None
        if synthesize_reply and reply and not self._barge_in_event.is_set() and self._generation_id == my_gen:
            self.state = TurnState.SPEAKING
            temp_out = output_tts_wav
            cleanup_temp = False
            if temp_out is None:
                temp_out = create_scratch_file(suffix=".wav", prefix="tl_tts_")
                cleanup_temp = True
            try:
                tts_res = self.tts.synthesize(
                    reply,
                    temp_out,
                    language=language,
                    play_audio=play_audio,
                    playback_device_id=playback_device_id,
                    expected_generation=self.tts.playback.generation_id if play_audio else None,
                )
            finally:
                if cleanup_temp and os.path.exists(temp_out):
                    os.remove(temp_out)

        if self._barge_in_event.is_set() or self._generation_id != my_gen or (tts_res and tts_res.playback_status == "interrupted"):
            self.state = TurnState.INTERRUPTED
        else:
            self.state = TurnState.IDLE

        return VoiceTurnResult(
            state=self.state,
            vad=vad_res,
            stt=stt_res,
            speaker_estimate=spk_res,
            brain_reply=reply,
            execution_target=str(brain_out.get("execution_target", "")),
            tts=tts_res,
            total_e2e_s=round(time.perf_counter() - t0, 3),
        )
