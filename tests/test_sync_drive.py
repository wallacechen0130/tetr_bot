"""sync_drive 的參數解析與複製決策測試。"""

from __future__ import annotations

from pathlib import Path

from scripts.sync_drive import parse_subdirs


def test_parse_subdirs_comma_separated():
    assert parse_subdirs(["checkpoints,runs"]) == ("checkpoints", "runs")


def test_parse_subdirs_space_separated():
    # PowerShell 有時會把未加引號的 a,b 合併成一個 "a b" 字串
    assert parse_subdirs(["checkpoints runs"]) == ("checkpoints", "runs")


def test_parse_subdirs_multiple_arguments():
    assert parse_subdirs(["checkpoints", "runs"]) == ("checkpoints", "runs")


def test_parse_subdirs_trims_and_ignores_empty():
    assert parse_subdirs([" checkpoints , runs ", ""]) == ("checkpoints", "runs")
    assert parse_subdirs([]) == ()


def test_parse_subdirs_keeps_unknown_names():
    """不存在的名稱要留給 sync() 去提示，而不是默默丟掉。"""

    assert parse_subdirs(["nope"]) == ("nope",)


def test_run_script_exists():
    assert Path("run.ps1").is_file()
