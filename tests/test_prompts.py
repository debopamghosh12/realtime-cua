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
