from pathlib import Path
from types import SimpleNamespace
import subprocess
import traceback
import sys

import pytest

from sdilej_to_prehrajto.language import (
    AudioSampleError,
    LanguageDetectionError,
    WhisperLanguageDetector,
)


@pytest.mark.parametrize('explicit,expected', [(None, 'small'), ('medium', 'medium')])
def test_fast_and_deep_detectors_select_independent_models(monkeypatch, explicit, expected):
    monkeypatch.setenv('WHISPER_MODEL', 'small')
    seen = []
    monkeypatch.setitem(sys.modules, 'faster_whisper', SimpleNamespace(
        WhisperModel=lambda model, **kwargs: seen.append(model) or object()))
    detector = WhisperLanguageDetector(model_name=explicit)
    detector._load_model()
    assert seen == [expected]
    assert detector.model_name == expected


def test_remote_sample_has_bounded_ffmpeg_timeout(monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["timeout"] = kwargs["timeout"]
        Path(command[-1]).write_bytes(b"wav")
        return SimpleNamespace(returncode=0)

    class FakeModel:
        def transcribe(self, _path, **_kwargs):
            return [], SimpleNamespace(language="cs", language_probability=0.9)

    monkeypatch.delenv("WHISPER_FFMPEG_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr("subprocess.run", fake_run)
    detector = WhisperLanguageDetector(seconds=75)
    detector._model = FakeModel()

    assert detector.detect("https://stream.example/video") == ("cs", 0.9)
    assert seen["timeout"] == 120
    command = seen["command"]
    assert command[command.index("-rw_timeout") + 1] == "120000000"
    assert "-nostdin" in command


def test_fast_audio_uses_only_remaining_budget(monkeypatch):
    monkeypatch.setattr("sdilej_to_prehrajto.language.time.monotonic", lambda: 100)
    timeouts = []

    def timeout(command, *, timeout, **_kwargs):
        assert command[command.index("-rw_timeout") + 1] == "12000000"
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr("subprocess.run", timeout)
    detector = WhisperLanguageDetector(seconds=75)
    with pytest.raises(AudioSampleError, match="timed out after 12 seconds"):
        detector.detect("https://stream.example/video", deadline=112)
    assert timeouts == [12]


def test_consensus_samples_share_one_deadline(monkeypatch):
    offsets = []
    detector = WhisperLanguageDetector(deep_review=True)

    def detect_at(_url, offset, *, deadline):
        offsets.append((offset, deadline))
        return "cs", 0.9

    monkeypatch.setattr(detector, "_detect_at", detect_at)
    assert detector.detect_consensus("media", 6000, deadline=1234) == ("cs", 0.9)
    assert offsets == [(1200, 1234), (2700, 1234), (4200, 1234)]


def test_stuck_whisper_worker_is_killed_after_timeout(tmp_path) -> None:
    class FakeConnection:
        closed = False

        def send(self, _sample):
            return None

        def poll(self, _timeout):
            return False

        def close(self):
            self.closed = True

    class FakeProcess:
        killed = False
        joined = False

        def is_alive(self):
            return True

        def kill(self):
            self.killed = True

        def join(self, timeout):
            assert timeout == 5
            self.joined = True

    connection = FakeConnection()
    process = FakeProcess()
    detector = WhisperLanguageDetector(inference_timeout_seconds=1)
    detector._worker_connection = connection
    detector._worker_process = process
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"wav")

    with pytest.raises(LanguageDetectionError, match="inference timed out"):
        detector._transcribe(sample)

    assert connection.closed
    assert process.killed
    assert process.joined


def test_ffmpeg_timeout_is_recoverable_and_does_not_expose_session(monkeypatch):
    sample_paths = []

    def timeout(command, **kwargs):
        sample_paths.append(Path(command[-1]))
        sample_paths[-1].write_bytes(b"partial")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr("subprocess.run", timeout)
    monkeypatch.delenv("WHISPER_FFMPEG_TIMEOUT_SECONDS", raising=False)
    detector = WhisperLanguageDetector(seconds=75)
    media_url = "https://source.example/video?session=private-token"
    with pytest.raises(AudioSampleError, match="timed out after 120 seconds") as caught:
        detector.detect(media_url)

    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "private-token" not in diagnostic
    assert "source.example" not in diagnostic
    assert not sample_paths[0].parent.exists()


@pytest.mark.parametrize('probabilities', [
    [.473, .730, .456, .501],
    [.334, .334, .334, .334],
    [.50, .64, .60, .55],
])
def test_unanimous_sections_preserve_the_strongest_observed_confidence(monkeypatch, probabilities):
    detector = WhisperLanguageDetector()
    remaining = iter(probabilities[1:])
    offsets = []

    def detect_at(_url, offset):
        offsets.append(offset)
        return 'es', next(remaining)

    monkeypatch.setattr(detector, '_detect_at', detect_at)
    language, confidence = detector.detect_consensus('media', 6000, initial=('es', probabilities[0]))
    assert language == 'es'
    assert confidence == max(probabilities)
    assert offsets == [1500, 3000, 4500]
    # Unanimous weak guesses cannot manufacture confidence above the floor.
    assert (confidence >= .65) == any(value >= .65 for value in probabilities)


def test_conflicting_sections_do_not_use_the_single_strongest_sample(monkeypatch):
    detector = WhisperLanguageDetector()
    samples = iter([('es', .97), ('en', .45), ('en', .49), ('en', .4), ('es', .3)])
    monkeypatch.setattr(detector, '_detect_at', lambda *_args: next(samples))
    language, confidence = detector.detect_consensus('media', 6000, initial=('es', .3))
    assert language == 'es'
    assert confidence == pytest.approx((.3 + .97) / 2)
    assert confidence < .65


def test_unanimous_speech_overrides_an_unconfirmed_filename_hint(monkeypatch):
    detector = WhisperLanguageDetector()
    samples = iter([('es', .73), ('es', .46), ('es', .50)])
    monkeypatch.setattr(detector, '_detect_at', lambda *_args: next(samples))
    assert detector.detect_consensus('media', 6000, initial=('es', .47),
                                     preferred_language='cs') == ('es', .73)


@pytest.mark.parametrize('extra,accepted', [
    ([('en', .984), ('en', .334)], True),
    ([('en', .79), ('en', .334)], False),
    ([('en', .984), ('cs', .90)], False),
])
def test_sparse_speech_requires_two_strong_independent_sections(monkeypatch, extra, accepted):
    detector = WhisperLanguageDetector()
    samples = iter([('nn', .242), ('en', .974), ('en', .334), *extra])
    offsets = []
    def detect(_url, offset):
        offsets.append(offset)
        return next(samples)
    monkeypatch.setattr(detector, '_detect_at', detect)
    language, confidence = detector.detect_consensus('media', 6000, initial=('en', .334))
    assert language == 'en'
    assert offsets == [1500, 3000, 4500, 2100, 3900]
    assert (confidence >= .65) == accepted
    if accepted:
        assert confidence == .974


def test_confident_competing_language_prevents_sparse_speech_recovery(monkeypatch):
    detector = WhisperLanguageDetector()
    samples = iter([('es', .70), ('en', .974), ('en', .334)])
    monkeypatch.setattr(detector, '_detect_at', lambda *_args: next(samples))
    language, confidence = detector.detect_consensus('media', 6000, initial=('en', .334))
    assert language == 'en'
    assert confidence < .65


def test_deep_review_uses_different_speech_samples(monkeypatch):
    detector = WhisperLanguageDetector(deep_review=True)
    offsets = []
    def sample(_url, offset):
        offsets.append(offset)
        return "cs", .9
    monkeypatch.setattr(detector, "_detect_at", sample)
    assert detector.detect_consensus("sample", 6000) == ("cs", .9)
    assert offsets == [1200, 2700, 4200]
