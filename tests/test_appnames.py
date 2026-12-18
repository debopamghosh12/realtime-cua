import logging

import pytest

from realtime_cua.appnames import APP_NAMES, AppNameCorrector


@pytest.fixture
def fix():
    return AppNameCorrector()


def test_default_app_names():
    assert APP_NAMES == ("Notepad", "Calculator", "Chrome", "Settings", "File Explorer")


@pytest.mark.parametrize("raw,expected", [
    ("Open loadpad.", "Open Notepad."),
    ("Open look bad.", "Open Notepad."),
    ("Open, load, tab.", "Open Notepad."),
    ("Close, calculate.", "Close Calculator."),
    ("Open load pad.", "Open Notepad."),
    ("Open note that.", "Open Notepad."),
    ("open loadpad and type hello", "open Notepad and type hello"),
    ("Launch crome.", "Launch Chrome."),
    ("Switch to look bad.", "Switch to Notepad."),
    ("Go to setting.", "Go to Settings."),
    ("Open file explore.", "Open File Explorer."),
    ("Open the load pad.", "Open the Notepad."),
])
def test_real_mishearings_are_corrected(fix, raw, expected):
    result = fix.correct(raw)
    assert result.text == expected and result.raw == raw and result.changed


@pytest.mark.parametrize("text", [
    "Scroll down.", "Open Notepad.", "open notepad", "Click the submit button.", "Open a new tab.",
    "Open new tab.", "Close the window.", "Open calendar.", "Open camera.", "Open notes.", "Open the file.",
    "Open Chrome and search for weather.", "Open Google.", "Open code.", "Open Paint.", "Close it.",
    "Type load pad.", "Open Spotify.", "Open control panel.", "",
])
def test_normal_words_are_left_alone(fix, text):
    result = fix.correct(text)
    assert result.text == text and not result.changed and result.changes == []


def test_threshold_is_configurable():
    assert AppNameCorrector(threshold=95).correct("Open look bad.").text == "Open look bad."
    assert AppNameCorrector(threshold=40).correct("Open control.").changed


def test_keep_list_is_configurable():
    assert AppNameCorrector(keep=()).correct("Open new tab.").text == "Open Notepad."
    assert AppNameCorrector(keep=("loadpad",)).correct("Open loadpad.").text == "Open loadpad."


def test_custom_app_names():
    fix = AppNameCorrector(app_names=("Paint", "Spotify"))
    assert fix.correct("Open spotty fly.").text == "Open Spotify."
    assert fix.correct("Open loadpad.").text == "Open loadpad."


def test_change_records_what_was_replaced(fix):
    (change,) = fix.correct("Open look bad.").changes
    assert (change.heard, change.name) == ("look bad", "Notepad") and 60 <= change.score <= 100


def test_every_correction_is_logged(fix, caplog):
    with caplog.at_level(logging.INFO, logger="realtime_cua.appnames"):
        fix.correct("Open look bad.")
        fix.correct("Scroll down.")
    assert len(caplog.records) == 1
    assert "corrected 'Open look bad.' -> 'Open Notepad.'" in caplog.records[0].getMessage()
