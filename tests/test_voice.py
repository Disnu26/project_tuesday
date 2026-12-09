import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tuesday.voice import conversation, session, wake
from tuesday.voice.audio import RATE, RejectedVoice, _read, trim_recording
from tuesday.voice.diagnostics import voice_log


class ConversationTests(unittest.TestCase):
    def test_follow_up_has_context_and_stop_phrase_skips_inference(self):
        models = Mock()
        models.transcribe.side_effect = ["Remember the word sapphire.", "What was the word?", "Stop listening."]
        generate = Mock(side_effect=["I will remember sapphire.", "Sapphire."])
        with patch.object(conversation, "capture") as capture, patch.object(conversation, "speak") as speak:
            conversation.run_conversation(models, 5, generate, lambda: True, Mock())

        self.assertEqual([call.args[0] for call in capture.call_args_list], [12, 30, 30])
        self.assertEqual(generate.call_count, 2)
        generate.assert_any_call("Remember the word sapphire.", ())
        generate.assert_any_call("What was the word?", (("Remember the word sapphire.", "I will remember sapphire."),))
        self.assertEqual([call.args[0] for call in speak.call_args_list], ["I will remember sapphire.", "Sapphire."])

    def test_no_follow_up_ends_the_session_and_next_wake_starts_fresh(self):
        models = Mock()
        models.transcribe.side_effect = ["First question", "Another question"]
        generate = Mock(return_value="Short answer.")
        with (
            patch.object(conversation, "capture", side_effect=[
                np.zeros(RATE), RejectedVoice(reason="no_clear_speech"),
                np.zeros(RATE), RejectedVoice(reason="no_clear_speech"),
            ]),
            patch.object(conversation, "speak"),
        ):
            conversation.run_conversation(models, None, generate, lambda: True, Mock())
            conversation.run_conversation(models, None, generate, lambda: True, Mock())
        self.assertEqual([call.args[1] for call in generate.call_args_list], [(), ()])


class RecordingTests(unittest.TestCase):
    def test_recording_stops_after_speech_and_trailing_silence(self):
        mic = Mock()
        quiet = np.zeros((RATE // 10, 1), dtype=np.float32)
        speech = np.full_like(quiet, 0.03)
        # Include a pause between the digits and the question.
        blocks = [quiet] * 17 + [speech] * 18 + [quiet] * 8 + [speech] * 11 + [quiet] * 30
        mic.read.side_effect = [(block, False) for block in blocks]
        audio = _read(mic, 80, lambda: True, (0.002, 1.5))
        self.assertEqual(mic.read.call_count, 17 + 18 + 8 + 11 + 11)
        self.assertEqual(np.count_nonzero(audio), 29 * len(speech))

    def test_silence_without_speech_keeps_the_initial_window(self):
        mic = Mock()
        mic.read.return_value = (np.zeros((RATE // 10, 1)), False)
        _read(mic, 20, lambda: True, (0.002, 1.5))
        self.assertEqual(mic.read.call_count, 20)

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


class WakeTests(unittest.TestCase):
    def test_open_listener_replies_without_enrollment_or_code(self):
        audio = np.zeros(RATE)
        generate = Mock(return_value="Local reply.")
        trace = Mock()
        with (
            patch.object(wake, "profile_path") as profile,
            patch.object(wake, "load_voice_profile") as load,
            patch.object(wake, "desktop_unlocked", return_value=True),
            patch.object(wake, "WakeDetector") as detector,
            patch.object(wake, "WakePhraseRecognizer") as backup,
            patch.object(wake, "Models") as models,
            patch.object(wake, "capture", return_value=audio),
            patch.object(wake, "speak") as speak,
            patch.object(wake, "new_challenge") as challenge,
            patch("builtins.print"),
        ):
            detector.return_value.wait.side_effect = [wake.WakeCandidate(audio, "backup"), KeyboardInterrupt]
            model = models.return_value
            backup.return_value.recognize.return_value = "hey tuesday"
            model.transcribe.return_value = "What is VRAM?"
            with self.assertRaises(KeyboardInterrupt):
                wake.run_wake(generate, None, trace)
        profile.assert_not_called()
        load.assert_not_called()
        challenge.assert_not_called()
        model.embed.assert_not_called()
        models.assert_called_once_with(wake.CACHE, transcribe=True, speaker_verification=False)
        generate.assert_called_once_with("What is VRAM?")
        speak.assert_called_once()
        self.assertEqual(speak.call_args.args[0], "Local reply.")
        self.assertNotIn("wake_speaker_check", [call.args[0] for call in trace.call_args_list])

    def test_backup_transcribes_only_after_the_owner_passes(self):
        candidate = wake.WakeCandidate(np.zeros(wake.RATE), "backup")
        enrolled = np.array([[1, 0]] * 3)
        models = Mock()
        recognize = Mock()
        models.embed.return_value = np.array([0, 1])
        self.assertFalse(wake.verify_wake(candidate, models, enrolled, None, lambda: True, recognize))
        recognize.assert_not_called()

        models.embed.return_value = np.array([1, 0])
        for phrase, expected in (
            ("hey tuesday", True), ("hi tuesday", True), ("tuesday", True), ("[unk] tuesday", False),
        ):
            recognize.return_value = phrase
            self.assertEqual(wake.verify_wake(candidate, models, enrolled, None, lambda: True, recognize), expected)

    def test_backup_uses_a_short_sound_span_after_keyword_miss(self):
        detector = wake.WakeDetector.__new__(wake.WakeDetector)
        detector.spotter = Mock()
        detector.detect = Mock(return_value=False)
        controls = Mock()
        controls.allowed.return_value = True
        quiet = np.zeros((wake.BLOCK_SIZE, 1), dtype=np.float32)
        sound = np.full_like(quiet, 0.04)
        with patch.object(wake.sounddevice, "InputStream") as stream:
            microphone = stream.return_value.__enter__.return_value
            microphone.read.side_effect = [
                (block, False) for block in [quiet] * 3 + [sound] * 8 + [quiet] * 6
            ]
            candidate = detector.wait(None, controls)
        self.assertEqual(candidate.source, "backup")
        self.assertEqual(np.count_nonzero(candidate.audio), 8 * wake.BLOCK_SIZE)

    def test_backup_discards_an_uninterrupted_long_sound(self):
        collector = wake.ShortUtterance()
        for rms in [0.04] * 30 + [0.0] * 8:
            self.assertIsNone(collector.push(np.full(wake.BLOCK_SIZE, rms), rms))

    def test_diagnostics_reports_input_levels_and_wake_detection(self):
        detector = wake.WakeDetector.__new__(wake.WakeDetector)
        detector.spotter = Mock()
        detector.detect = Mock(side_effect=[False] * 19 + [True])
        controls = Mock()
        controls.allowed.return_value = True
        trace = Mock()
        with patch.object(wake.sounddevice, "InputStream") as stream:
            microphone = stream.return_value.__enter__.return_value
            microphone.device = 5
            microphone.read.return_value = (
                np.full((wake.BLOCK_SIZE, 1), 0.04, dtype=np.float32), False,
            )
            self.assertIsNotNone(detector.wait(None, controls, trace))
        self.assertEqual(
            [call.args[0] for call in trace.call_args_list],
            ["wake_input_open", "wake_input_signal", "wake_phrase_detected"],
        )
        self.assertEqual(trace.call_args_list[1].kwargs["max_rms"], 0.04)

    def test_refinement_retries_unusable_audio_and_preserves_accepted_samples(self):
        enrolled = np.array([[1, 0]] * 3)
        path = Mock()
        path.is_file.return_value = True
        path.stat.return_value.st_mtime_ns = 10
        first, second, third = (np.full(3, value) for value in (1, 2, 3))
        with (
            patch.object(wake, "profile_path", return_value=path),
            patch.object(wake, "load_voice_profile", return_value=(enrolled, None)),
            patch.object(wake, "save_profile") as save,
            patch.object(wake, "desktop_unlocked", return_value=True),
            patch.object(wake, "Models") as models,
            patch.object(wake, "capture") as capture,
            patch("builtins.input") as prompt,
            patch("builtins.print"),
        ):
            capture.side_effect = [first, RejectedVoice("No audio"), second, third]
            models.return_value.embed.return_value = np.array([1, 0])
            wake.refine_wake(5)

        self.assertEqual(capture.call_count, 4)
        self.assertEqual(models.return_value.embed.call_count, 3)
        for call in capture.call_args_list:
            self.assertEqual(call.args, (7, 5))
            self.assertTrue(call.kwargs["end_on_silence"])
        self.assertEqual(prompt.call_args_list[1], prompt.call_args_list[2])
        save.assert_called_once()
        self.assertIs(save.call_args.args[1], enrolled)
        np.testing.assert_array_equal(save.call_args.args[2], enrolled)

    def test_mute_can_be_toggled_without_enabling_a_locked_desktop(self):
        profile = Mock()
        profile.is_file.return_value = True
        controls = wake.ListenerControls(profile)
        with (
            patch.object(wake.sys.stdin, "isatty", return_value=True),
            patch.object(wake.msvcrt, "kbhit", side_effect=[True, False, True, False]),
            patch.object(wake.msvcrt, "getwch", return_value="m"),
            patch.object(wake, "desktop_unlocked", return_value=False),
            patch("builtins.print"),
        ):
            self.assertFalse(controls.allowed())
            self.assertTrue(controls.muted)
            self.assertFalse(controls.allowed())
            self.assertFalse(controls.muted)
            self.assertIn("locked", controls.status)

    def test_lock_while_reading_discards_audio_and_closes_microphone(self):
        detector = wake.WakeDetector.__new__(wake.WakeDetector)
        detector.spotter = Mock()
        detector.detect = Mock()
        controls = Mock()
        controls.allowed.side_effect = [True, False]
        with patch.object(wake.sounddevice, "InputStream") as stream:
            stream.return_value.__enter__.return_value.read.return_value = (
                np.zeros((wake.BLOCK_SIZE, 1), dtype=np.float32), False,
            )
            self.assertIsNone(detector.wait(1, controls))
        detector.detect.assert_not_called()
        stream.return_value.__exit__.assert_called_once()


class VoiceGateTests(unittest.TestCase):
    def test_shareable_log_excludes_challenge_transcript_and_answer(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            with voice_log(Path(directory)) as trace:
                model = Mock()
                model.embed.return_value = np.array([1, 0])
                model.transcribe.return_value = "924578 private question"
                session.respond(
                    np.zeros(32000), "924578", model, np.array([[1, 0]] * 3),
                    lambda _: "private answer", Mock(), lambda: True, trace,
                )
            log = next(Path(directory).glob("voice-wake-*.jsonl")).read_text(encoding="utf-8")
        self.assertNotIn("924578", log)
        self.assertNotIn("private", log)
        events = [json.loads(line)["event"] for line in log.splitlines()]
        self.assertIn("transcription_finished", events)
        self.assertIn("reply_finished", events)
        self.assertEqual(events[-1], "session_stopped")

    def test_spoken_reply_removes_formatting_and_repeated_filler(self):
        text = "**Quick answer**\n1. VRAM stores [graphics data](https://example.com). Number number number one."
        self.assertEqual(
            session.spoken_reply(text),
            "Quick answer VRAM stores graphics data. Number one.",
        )

    def test_spoken_reply_has_a_hard_word_limit(self):
        text = " ".join(f"word{index}" for index in range(50))
        self.assertEqual(len(session.spoken_reply(text).split()), 40)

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
            session.listen(generate, owner_only=True)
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
