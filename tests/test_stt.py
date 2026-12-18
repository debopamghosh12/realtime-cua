import numpy as np
import pytest

from realtime_cua.stt import WhisperTranscriber, is_noise_transcript, normalize


def test_normalize_lowercases_strips_punctuation_and_brackets():
    assert normalize("  Open Notepad... no, Calculator! ") == "open notepad no calculator"
    assert normalize("[BLANK_AUDIO]") == ""
    assert normalize("(music) Click submit") == "click submit"
    assert normalize("don't") == "don't"


@pytest.mark.parametrize("text", ["", "Thank you.", "you", " Thanks for watching!", "[BLANK_AUDIO]", "Um."])
def test_noise_transcripts(text):
    assert is_noise_transcript(text)


@pytest.mark.parametrize("text", ["Thank you, close the window", "open notepad", "no"])
def test_real_transcripts_are_kept(text):
    assert not is_noise_transcript(text)


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self, *args, **kwargs):
        self.init = (args, kwargs)
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return iter([FakeSegment(" Open"), FakeSegment(" notepad.")]), None


def test_whisper_transcriber_loads_cpu_int8_and_joins_segments():
    made = []

    def factory(*args, **kwargs):
        made.append(FakeModel(*args, **kwargs))
        return made[-1]

    t = WhisperTranscriber("base.en", model_factory=factory)
    assert made[0].init == (("base.en",), {"device": "cpu", "compute_type": "int8", "num_workers": 2})
    assert t.transcribe(np.zeros(16000, np.float32)) == "Open notepad."
    kwargs = made[0].calls[0][1]
    assert kwargs["language"] == "en" and kwargs["beam_size"] == 1 and kwargs["vad_filter"] is False
    assert kwargs["condition_on_previous_text"] is False


def test_whisper_transcriber_skips_empty_audio():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model)
    assert t.transcribe(np.zeros(0, np.float32)) == "" and model.calls == []
