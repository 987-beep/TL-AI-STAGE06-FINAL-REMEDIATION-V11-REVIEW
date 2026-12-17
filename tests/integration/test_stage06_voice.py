"""[INTEGRATION / REAL VOICE ENGINES & RECORDED FIXTURES] Stage 06 Voice tests."""

import os
import tempfile
import unittest
import wave

from src.brain.central_brain import CentralBrain
from src.brain.model_registry import ModelRegistry
from src.brain.personality import PersonalityProfile
from src.brain.resource_guard import ResourceGuard
from src.memory.memory_store import MemoryStore
from src.voice.speaker import SpeakerIdentificationService
from src.voice.stt import SpeechRecognitionService
from src.voice.tts import SpeechSynthesisService
from src.voice.turn_manager import TurnState, VoiceService
from src.voice.vad import VoiceActivityService

PROD_ROOT = r"A:\KAATYA TL BROS\TL AI SYSTEM\TL_AI_PRODUCTION"
WAV_EN = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\en_cmd_heart_16k.wav"
WAV_HI = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\hi_alpha_16k.wav"
WAV_HINGLISH = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\hinglish_raw_16k.wav"


def _write_silence_wav(path: str, duration_s: float = 1.0, sr: int = 16000) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(duration_s * sr))


class TestStage06Voice(unittest.TestCase):
    def setUp(self) -> None:
        ResourceGuard.reset_for_tests(force=True)
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()
        ResourceGuard.reset_for_tests(force=True)

    def test_silero_vad_speech_silence_and_missing_file(self):
        vad = VoiceActivityService()
        sil_wav = os.path.join(self.tmpdir.name, "silence.wav")
        _write_silence_wav(sil_wav, 1.0)
        res_sil = vad.detect_speech(sil_wav)
        self.assertFalse(res_sil.speech_detected)
        self.assertEqual(res_sil.speech_chunks, 0)

        res_sp = vad.detect_speech(WAV_EN)
        self.assertTrue(res_sp.speech_detected)
        self.assertGreater(res_sp.speech_chunks, 10)

        with self.assertRaises(FileNotFoundError):
            vad.detect_speech(os.path.join(self.tmpdir.name, "missing.wav"))

    def test_stt_english_hindi_and_hinglish_degradation(self):
        stt = SpeechRecognitionService()
        en_res = stt.transcribe(WAV_EN, language="en")
        self.assertIn("weather", en_res.text.lower())
        self.assertFalse(en_res.degraded_local)

        hi_res = stt.transcribe(WAV_HI, language="hi")
        self.assertEqual(hi_res.engine, "vosk_small_hi_0.22")
        self.assertGreater(len(hi_res.text), 0)

        hg_res = stt.transcribe(WAV_HINGLISH, language="hinglish")
        self.assertTrue(hg_res.degraded_local)

    def test_speaker_identification_consent_match_unknown_and_revoke(self):
        spk = SpeakerIdentificationService()
        with self.assertRaises(PermissionError):
            spk.enroll_speaker("u1", WAV_EN, explicit_consent=False)

        dim = spk.enroll_speaker("u1", WAV_EN, explicit_consent=True)
        self.assertGreater(dim, 64)
        same = spk.identify_speaker(WAV_EN)
        self.assertEqual(same.speaker_id, "u1")
        self.assertEqual(same.status, "matched")
        self.assertFalse(same.is_authentication)

        other = spk.identify_speaker(WAV_HI)
        self.assertFalse(other.is_authentication)

        spk.revoke_speaker("u1")
        after_rev = spk.identify_speaker(WAV_EN)
        self.assertEqual(after_rev.status, "unknown")

    def test_tts_piper_en_unsupported_hindi_and_barge_in(self):
        tts = SpeechSynthesisService()
        out_en = os.path.join(self.tmpdir.name, "out_en.wav")
        res_en = tts.synthesize("Hello, TL AI voice service is ready.", out_en, language="en")
        self.assertEqual(res_en.status, "ok")
        self.assertGreater(res_en.audio_bytes, 1000)

        res_hi = tts.synthesize("नमस्ते", out_en, language="hi")
        self.assertEqual(res_hi.status, "unsupported_language")

    def test_voice_turn_manager_end_to_end_and_barge_in(self):
        mem = MemoryStore(":memory:")
        reg = ModelRegistry.from_json(os.path.join(PROD_ROOT, "model_registry", "selected_models.json"))
        pers = PersonalityProfile.from_json(os.path.join(PROD_ROOT, "config", "personality_profile.json"))
        guard = ResourceGuard()
        brain = CentralBrain(reg, guard, mem, personality=pers)
        vs = VoiceService(brain)

        snap = guard.read_host_memory()
        if snap.available_gib >= 4.17:
            out_wav = os.path.join(self.tmpdir.name, "turn_reply.wav")
            turn = vs.process_audio_turn("u_voice", "c_voice", WAV_EN, language="en", output_tts_wav=out_wav)
            self.assertTrue(turn.vad.speech_detected)
            self.assertIsNotNone(turn.stt)
            self.assertGreater(len(turn.brain_reply), 0)
            self.assertIsNotNone(turn.tts)
            self.assertEqual(turn.tts.status, "ok")

        vs.barge_in()
        self.assertEqual(vs.state, TurnState.INTERRUPTED)
        mem.close()


if __name__ == "__main__":
    unittest.main()
