from enzyagent.permissions import PermissionMode, decide_permission


def test_plan_mode_denies_mutating_tool() -> None:
    decision = decide_permission(
        "write_file",
        {"path": "x.txt"},
        mode=PermissionMode.PLAN,
    )

    assert not decision.allowed
    assert "read-only" in decision.reason


def test_read_only_tools_are_allowed_without_prompt() -> None:
    decision = decide_permission("read_file", {"path": "x.txt"}, mode=PermissionMode.DEFAULT)

    assert decision.allowed


def test_new_easy_agent_tools_are_classified() -> None:
    assert decide_permission(
        "web_fetch",
        {"url": "https://example.com"},
        mode=PermissionMode.PLAN,
    ).allowed
    assert decide_permission("weather", {"location": "武汉"}, mode=PermissionMode.PLAN).allowed
    assert not decide_permission("multi_edit", {"path": "x"}, mode=PermissionMode.PLAN).allowed
