import unittest
from unittest.mock import Mock, patch

import numpy as np

from tuesday.voice import session
from tuesday.voice.audio import RATE, RejectedVoice, trim_recording


class RecordingTests(unittest.TestCase):
    def test_quiet_speech_above_background_passes(self):
        noise = np.full(RATE * 2 // 5, 0.0003, dtype=np.float32)
        speech = np.full(RATE * 2, 0.003, dtype=np.float32)
        recording = np.concatenate((np.zeros(RATE), speech, np.zeros(RATE)))
        trimmed = trim_recording(recording, noise, 1.0)
        self.assertLess(len(trimmed), len(recording))
        self.assertGreaterEqual(len(trimmed), len(speech))

    def test_muted_input_reports_no_speech(self):
        with self.assertRaisesRegex(RejectedVoice, "No clear speech"):
            trim_recording(np.zeros(RATE * 2), np.zeros(RATE * 2 // 5), 1.0)

    def test_clipped_input_reports_clipping(self):
        with self.assertRaisesRegex(RejectedVoice, "clipped"):
            trim_recording(np.ones(RATE * 2), np.zeros(RATE * 2 // 5), 1.0)

    def test_brief_input_reports_detected_duration(self):
        recording = np.concatenate((np.full(RATE // 5, 0.02), np.zeros(RATE)))
        with self.assertRaisesRegex(RejectedVoice, "only 0.2s"):
            trim_recording(recording, np.zeros(RATE * 2 // 5), 1.0)


class VoiceGateTests(unittest.TestCase):
    def test_challenge_accepts_digits_or_words_and_preserves_question(self):
        self.assertEqual(session.challenge_prompt("One two three, four five six. What time?", "123456"), "What time?")
        self.assertEqual(session.challenge_prompt("123456, What time?", "123456"), "What time?")
        self.assertEqual(session.challenge_prompt("123457, What time?", "123456"), "")
        self.assertEqual(session.challenge_prompt("1234567, What time?", "123456"), "")
        self.assertEqual(session.challenge_prompt("Hello 123456, What time?", "123456"), "")

    def exercise(self, embeddings, transcript, desktop_states=None):
        profile = Mock()
        profile.is_file.return_value = True
        audio = np.zeros(48_000, dtype=np.float32)
        model = Mock()
        model.embed.side_effect = embeddings
        model.transcribe.return_value = transcript
        generate = Mock(return_value="A local reply")
        with (
            patch.object(session, "profile_path", return_value=profile),
            patch.object(session, "desktop_unlocked", side_effect=desktop_states or [True] * 4),
            patch.object(session, "Models", return_value=model),
            patch.object(session, "load_profile", return_value=np.array([[1, 0]] * 3)),
            patch.object(session, "capture", return_value=audio),
            patch.object(session.secrets, "choice", side_effect="123456"),
            patch.object(session, "speak") as speak,
            patch("builtins.input"),
        ):
            session.listen(generate)
        return model, generate, speak

    def test_non_owner_in_second_half_never_reaches_transcription(self):
        model, generate, speak = self.exercise([[1, 0], [1, 0], [0, 1]], "123456 question")
        model.transcribe.assert_not_called()
        generate.assert_not_called()
        speak.assert_not_called()

    def test_wrong_challenge_never_reaches_inference(self):
        _, generate, speak = self.exercise([[1, 0]] * 3, "654321 question")
        generate.assert_not_called()
        speak.assert_not_called()

    def test_verified_command_gets_spoken_reply(self):
        _, generate, speak = self.exercise([[1, 0]] * 3, "123456 Tell me something.")
        generate.assert_called_once_with("Tell me something.")
        speak.assert_called_once_with("A local reply")

    def test_lock_during_inference_suppresses_reply(self):
        _, generate, speak = self.exercise(
            [[1, 0]] * 3, "123456 Tell me something.", [True, True, True, False]
        )
        generate.assert_called_once()
        speak.assert_not_called()

    def test_locked_session_never_starts_verification(self):
        model, generate, speak = self.exercise([], "", [False])
        model.embed.assert_not_called()
        generate.assert_not_called()
        speak.assert_not_called()
