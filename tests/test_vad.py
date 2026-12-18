import numpy as np

from realtime_cua.vad import EnergyVAD

BLOCK = 480  # 30 ms at 16 kHz


def silence(amp=0.0005, seed=0):
    return (np.random.default_rng(seed).standard_normal(BLOCK) * amp).astype(np.float32)


def voice(amp=0.1):
    t = np.arange(BLOCK) / 16000
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_silence_is_not_speech():
    vad = EnergyVAD()
    assert not any(vad.is_speech(silence(seed=i)) for i in range(50))


def test_voice_is_speech_after_silence():
    vad = EnergyVAD()
    for i in range(20):
        vad.is_speech(silence(seed=i))
    assert vad.is_speech(voice())


def test_noise_floor_adapts_to_steady_background():
    vad = EnergyVAD()
    hum = [silence(amp=0.02, seed=i) for i in range(100)]  # noisy room, no speech
    results = [vad.is_speech(b) for b in hum]
    assert not any(results[20:])


def test_speech_over_noise_still_detected():
    vad = EnergyVAD()
    for i in range(100):
        vad.is_speech(silence(amp=0.02, seed=i))
    assert vad.is_speech(voice(amp=0.2))


def test_floor_does_not_learn_from_speech():
    vad = EnergyVAD()
    for i in range(20):
        vad.is_speech(silence(seed=i))
    for _ in range(200):  # long speech must not raise the floor until speech stops counting
        assert vad.is_speech(voice())


def test_speech_at_very_start_is_detected():
    assert EnergyVAD().is_speech(voice())


def test_sudden_steady_noise_rebaselines_after_max_run():
    vad = EnergyVAD(block_ms=30, max_speech_run_s=3.0)
    for i in range(20):
        vad.is_speech(silence(seed=i))
    fan = [silence(amp=0.05, seed=100 + i) for i in range(300)]  # 9 s of a fan that just turned on
    results = [vad.is_speech(b) for b in fan]
    assert results[0] and not any(results[120:])  # re-baselined after ~3 s
