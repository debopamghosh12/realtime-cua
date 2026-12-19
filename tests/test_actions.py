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
