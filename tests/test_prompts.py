from realtime_cua.prompts import SYSTEM_PROMPT, build_turn_text


def test_system_prompt_states_the_rules():
    p = SYSTEM_PROMPT.lower()
    for phrase in ["only by calling functions", "0-1000", "in order", "done", "never press esc", "wait"]:
        assert phrase in p, phrase


def test_turn_text_has_only_the_pending_instruction_and_what_was_done():
    t = build_turn_text("type hello", ["hotkey(win)", 'type_text("notepad")'], completed=["Open Notepad"])
    assert "Pending instruction: type hello" in t
    assert 'type_text("notepad")' in t and "hotkey(win)" in t
    assert "Open Notepad" in t
    assert t.index("Pending instruction") > t.index("Open Notepad")  # context first, task last


def test_turn_text_without_history():
    t = build_turn_text("open notepad", [])
    assert "Actions already performed for this instruction: none" in t
    assert "Earlier instructions" not in t


def test_history_is_kept_short():
    t = build_turn_text("x", [f"click({i},{i})" for i in range(40)], completed=[f"task {i}" for i in range(10)])
    assert "click(0,0)" not in t and "click(39,39)" in t  # only the most recent actions
    assert "task 0" not in t and "task 9" in t


# ---------- prompt v2: built for small models ----------

from realtime_cua.prompts import PROMPTS  # noqa: E402


def test_previous_prompt_is_kept_for_comparison_and_v2_is_the_default():
    assert set(PROMPTS) == {"v1", "v2"} and SYSTEM_PROMPT == PROMPTS["v2"]
    assert "Windows shortcuts" not in PROMPTS["v1"]


def test_v2_asks_for_the_whole_sequence_in_one_response():
    p = SYSTEM_PROMPT.lower()
    assert "full sequence" in p and "one response" in p


def test_v2_has_the_shortcut_cheat_sheet():
    p = SYSTEM_PROMPT.lower()
    for line in ['["win", "i"]', "settings", '["win", "e"]', "file explorer", '["win", "r"]', "run",
                 '["alt", "f4"]', "close"]:
        assert line in p, line
    assert 'hotkey ["win"], type_text the app name, hotkey ["enter"]' in p


def test_v2_has_two_short_examples():
    assert SYSTEM_PROMPT.count("Example") == 2
    assert 'type_text("notepad")' in SYSTEM_PROMPT and 'type_text("hello")' in SYSTEM_PROMPT


def test_v2_keeps_the_rules_and_is_fixed_text():
    p = SYSTEM_PROMPT.lower()
    for phrase in ["only by calling functions", "0-1000", "never press esc", "done", "wait"]:
        assert phrase in p
    assert "{" not in SYSTEM_PROMPT.replace('{"', "").replace("{}", "")  # no template slots
