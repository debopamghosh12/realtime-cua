import pytest

from realtime_cua.actions import ACTION_NAMES, FUNCTION_DECLARATIONS, Action, ActionError, describe, parse_action, to_pixels


def test_declarations_cover_exact_names_in_order():
    assert ACTION_NAMES == ("click", "double_click", "type_text", "hotkey", "scroll", "wait", "done")
    assert [d["name"] for d in FUNCTION_DECLARATIONS] == list(ACTION_NAMES)
    assert all(d["parameters"]["type"] == "object" and d["description"] for d in FUNCTION_DECLARATIONS)


def test_click_is_tagged_and_mapped_to_screen_pixels():
    a = parse_action("click", {"x": 500, "y": 250}, frame_id=7, intent_version=3, screen_wh=(1920, 1080))
    assert isinstance(a, Action)
    assert (a.name, a.args, a.frame_id, a.intent_version) == ("click", {"x": 500, "y": 250}, 7, 3)
    assert a.point == (500, 250) and a.pixel == (960, 270)


def test_integral_floats_are_coerced():
    assert parse_action("click", {"x": 500.0, "y": 10}, 1, 1).args == {"x": 500, "y": 10}
    assert parse_action("wait", {"ms": 250.0}, 1, 1).args == {"ms": 250}


def test_optional_and_default_arguments():
    assert parse_action("scroll", {"direction": "down"}, 1, 1).args == {"direction": "down", "amount": 3}
    assert parse_action("done", {}, 1, 1).args == {"reason": ""}
    assert parse_action("hotkey", {"keys": ["Ctrl", "S"]}, 1, 1).args == {"keys": ["ctrl", "s"]}


@pytest.mark.parametrize("name,args", [
    ("click", {"x": 1001, "y": 0}), ("click", {"x": 5}), ("click", {"x": "5", "y": 5}), ("click", {"x": 1.5, "y": 2}),
    ("double_click", {"x": -1, "y": 0}), ("rm_rf", {}), ("type_text", {"text": "a" * 501}), ("type_text", {}),
    ("hotkey", {"keys": []}), ("hotkey", {"keys": ["a", "b", "c", "d", "e"]}), ("hotkey", {"keys": "ctrl+s"}),
    ("scroll", {"direction": "sideways"}), ("scroll", {"direction": "up", "amount": 21}),
    ("wait", {"ms": 5001}), ("wait", {"ms": -1}), ("click", {"x": 1, "y": 2, "z": 3}), ("done", {"reason": 5}),
    ("click", None),
])
def test_invalid_calls_are_rejected(name, args):
    with pytest.raises(ActionError):
        parse_action(name, args, 1, 1)


@pytest.mark.parametrize("keys", [["esc"], ["Escape"], ["ctrl", "ESC"]])
def test_escape_is_never_allowed_because_it_is_the_kill_switch(keys):
    with pytest.raises(ActionError):
        parse_action("hotkey", {"keys": keys}, 1, 1)


def test_to_pixels_corners_and_centre():
    assert to_pixels(0, 0, (1920, 1080)) == (0, 0)
    assert to_pixels(1000, 1000, (1920, 1080)) == (1919, 1079)
    assert to_pixels(500, 500, (2560, 1440)) == (1280, 720)


def test_describe_is_short_and_readable():
    assert describe(parse_action("click", {"x": 512, "y": 300}, 1, 1)) == "click(512,300)"
    assert describe(parse_action("type_text", {"text": "hello"}, 1, 1)) == 'type_text("hello")'
    assert describe(parse_action("hotkey", {"keys": ["win"]}, 1, 1)) == "hotkey(win)"
    assert describe(parse_action("scroll", {"direction": "down", "amount": 5}, 1, 1)) == "scroll(down,5)"
    assert describe(parse_action("wait", {"ms": 500}, 1, 1)) == "wait(500ms)"
    assert describe(parse_action("done", {"reason": "ok"}, 1, 1)) == 'done("ok")'


# ---------- plan(steps) and the blind-step rule ----------

from realtime_cua.actions import BlindGuard, declarations  # noqa: E402

STEPS = [{"action": "hotkey", "keys": ["win"]}, {"action": "wait", "ms": 500},
         {"action": "type_text", "text": "notepad"}, {"action": "done", "reason": "ok"}]


def test_plan_parses_into_ordinary_actions_tagged_like_the_plan():
    p = parse_action("plan", {"steps": STEPS}, frame_id=7, intent_version=3)
    steps = p.args["steps"]
    assert [s.name for s in steps] == ["hotkey", "wait", "type_text", "done"]
    assert all((s.frame_id, s.intent_version) == (7, 3) for s in steps)
    assert steps[0].args == {"keys": ["win"]}


def test_plan_step_points_map_to_screen_pixels():
    p = parse_action("plan", {"steps": [{"action": "click", "x": 500, "y": 500}]}, 1, 1, screen_wh=(1921, 1081))
    assert p.args["steps"][0].pixel == (960, 540)


def test_plan_ignores_null_arguments_the_api_may_send():
    p = parse_action("plan", {"steps": [{"action": "hotkey", "keys": ["win"], "text": None, "x": None}]}, 1, 1)
    assert p.args["steps"][0].args == {"keys": ["win"]}


@pytest.mark.parametrize("args", [
    {"steps": []}, {"steps": "hotkey"}, {}, {"steps": [{"keys": ["win"]}]},
    {"steps": [{"action": "plan", "steps": []}]}, {"steps": [{"action": "hotkey", "keys": ["esc"]}]},
    {"steps": [{"action": "wait", "ms": 1}] * 21}, {"steps": [STEPS[0]], "extra": 1},
])
def test_invalid_plans_are_rejected(args):
    with pytest.raises(ActionError):
        parse_action("plan", args, 1, 1)


def test_describe_plan():
    assert describe(parse_action("plan", {"steps": STEPS}, 1, 1)) == "plan(4 steps)"


def test_plan_is_declared_only_when_enabled():
    assert "plan" not in [d["name"] for d in declarations(False)]
    decl = {d["name"]: d for d in declarations(True)}
    assert "plan" in decl and set(decl) >= set(a for a in ACTION_NAMES)
    step = decl["plan"]["parameters"]["properties"]["steps"]["items"]
    assert set(step["properties"]["action"]["enum"]) == set(ACTION_NAMES)


def acts(*calls):
    return [parse_action(n, a, 1, 1) for n, a in calls]


def guard_run(actions):
    g = BlindGuard()
    return [a.name for a in actions if g.allow(a)], g


def test_keyboard_steps_always_run_blind():
    kept, g = guard_run(acts(("hotkey", {"keys": ["win"]}), ("wait", {"ms": 1}), ("type_text", {"text": "x"}),
                             ("hotkey", {"keys": ["enter"]}), ("done", {})))
    assert kept == ["hotkey", "wait", "type_text", "hotkey", "done"] and g.deferred == []


def test_a_click_before_any_screen_change_keeps_its_coordinates():
    kept, _ = guard_run(acts(("wait", {"ms": 1}), ("click", {"x": 1, "y": 1}), ("type_text", {"text": "x"})))
    assert kept == ["wait", "click", "type_text"]


@pytest.mark.parametrize("pointer", [("click", {"x": 1, "y": 1}), ("double_click", {"x": 1, "y": 1}),
                                     ("scroll", {"direction": "down"})])
def test_pointer_step_after_a_screen_change_is_deferred_with_everything_after_it(pointer):
    kept, g = guard_run(acts(("hotkey", {"keys": ["win"]}), ("wait", {"ms": 1}), pointer,
                             ("type_text", {"text": "x"}), ("done", {})))
    assert kept == ["hotkey", "wait"]
    assert [a.name for a in g.deferred] == [pointer[0], "type_text", "done"]


def test_a_click_itself_changes_the_screen():
    kept, g = guard_run(acts(("click", {"x": 1, "y": 1}), ("click", {"x": 2, "y": 2})))
    assert kept == ["click"] and len(g.deferred) == 1
