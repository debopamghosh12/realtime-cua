import numpy as np
import pytest

from realtime_cua.stt import DEFAULT_VOCABULARY, WhisperTranscriber, is_noise_transcript, normalize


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
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False)
    assert t.transcribe(np.zeros(0, np.float32)) == "" and model.calls == []


# ---------- latency: warm-up and decoding options ----------

def test_warms_up_at_startup_with_one_second_of_silence():
    model = FakeModel()
    WhisperTranscriber("base.en", model_factory=lambda *a, **k: model)
    assert len(model.calls) == 1
    audio, _ = model.calls[0]
    assert len(audio) == 16000 and not audio.any()


def test_warmup_can_be_skipped():
    model = FakeModel()
    WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False)
    assert model.calls == []


def test_fast_decoding_options_on_every_call():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False)
    t.transcribe(np.ones(8000, np.float32))
    kwargs = model.calls[0][1]
    assert kwargs["beam_size"] == 1 and kwargs["condition_on_previous_text"] is False
    assert kwargs["without_timestamps"] is True and kwargs["vad_filter"] is False


# ---------- accuracy: vocabulary hint ----------

def test_default_vocabulary_has_the_requested_words():
    for word in ["Notepad", "Calculator", "Chrome", "Settings", "File Explorer", "click", "double click",
                 "type", "scroll", "open", "close", "button", "tab"]:
        assert word in DEFAULT_VOCABULARY


def test_default_hint_is_an_initial_prompt_with_the_vocabulary():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False)
    t.transcribe(np.ones(8000, np.float32))
    kwargs = model.calls[0][1]
    assert all(w in kwargs["initial_prompt"] for w in DEFAULT_VOCABULARY)
    assert kwargs.get("hotwords") is None


def test_hotwords_hint_mode():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False,
                           vocabulary=("Notepad", "Paint"), hint="hotwords")
    t.transcribe(np.ones(8000, np.float32))
    kwargs = model.calls[0][1]
    assert kwargs["hotwords"] == "Notepad, Paint" and kwargs.get("initial_prompt") is None


def test_no_hint_mode():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False, hint="none")
    t.transcribe(np.ones(8000, np.float32))
    kwargs = model.calls[0][1]
    assert kwargs.get("initial_prompt") is None and kwargs.get("hotwords") is None


def test_unknown_hint_mode_rejected():
    with pytest.raises(ValueError):
        WhisperTranscriber("base.en", model_factory=lambda *a, **k: FakeModel(), warmup=False, hint="magic")


def test_custom_vocabulary_replaces_default():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False, vocabulary=("Blender",))
    t.transcribe(np.ones(8000, np.float32))
    assert "Blender" in model.calls[0][1]["initial_prompt"] and "Notepad" not in model.calls[0][1]["initial_prompt"]


@pytest.mark.parametrize("text", ["click, click, click,", "Click click click click.", "scroll scroll scroll"])
def test_hint_word_repeated_is_noise(text):
    assert is_noise_transcript(text)


@pytest.mark.parametrize("text", ["click click", "double click the tab", "scroll down scroll down"])
def test_repetition_rule_keeps_real_commands(text):
    assert not is_noise_transcript(text)


# ---------- per-call cost: depends only on the audio given ----------

def test_every_call_gets_the_same_fixed_options_and_only_its_own_audio():
    model = FakeModel()
    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: model, warmup=False)
    clips = [np.ones(n, np.float32) for n in (16000, 24000, 16000, 32000, 16000)]
    for clip in clips:
        t.transcribe(clip)
    assert [len(a) for a, _ in model.calls] == [len(c) for c in clips]  # nothing carried between calls
    assert all(kw == model.calls[0][1] for _, kw in model.calls)  # prompt does not grow


def test_stats_report_time_per_second_of_audio_and_exclude_warmup():
    now = {"t": 0.0}

    class TimedModel(FakeModel):
        def transcribe(self, audio, **kwargs):
            now["t"] += 0.1 + 0.2 * len(audio) / 16000  # 100 ms + 200 ms per second of audio
            return super().transcribe(audio, **kwargs)

    t = WhisperTranscriber("base.en", model_factory=lambda *a, **k: TimedModel(), clock=lambda: now["t"])
    assert t.stats.calls == 0  # warm-up is not counted
    t.transcribe(np.ones(16000, np.float32))
    t.transcribe(np.ones(32000, np.float32))
    s = t.stats
    assert s.calls == 2 and s.audio_s == pytest.approx(3.0) and s.busy_s == pytest.approx(0.8)
    assert s.ms_per_audio_s == pytest.approx(800 / 3)
    assert s.last == (pytest.approx(2.0), pytest.approx(0.5))  # (audio seconds, seconds taken)


def test_default_model_is_tiny_en():
    made = []
    WhisperTranscriber(model_factory=lambda *a, **k: made.append(a) or FakeModel(), warmup=False)
    assert made[0][0] == "tiny.en"
