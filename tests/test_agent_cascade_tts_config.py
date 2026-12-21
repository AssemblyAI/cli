"""`assembly agent-cascade --tts-config` and the word-timings setting.

The TTS session sends ``word_timestamps``; ``word_boundaries`` is its earlier name, kept
as a deprecated ``--tts-config`` key that warns, and refused when the two disagree.
"""

from __future__ import annotations

import json

import pytest

from aai_cli.commands.agent_cascade import _exec
from aai_cli.core.errors import UsageError


def test_parse_tts_config_word_timestamps_passes_without_a_warning(capsys):
    assert _exec._parse_tts_config(("word_timestamps=false",), json_mode=False) == {
        "word_timestamps": "false"
    }
    assert capsys.readouterr().err == ""


def test_parse_tts_config_word_boundaries_is_kept_with_a_deprecation_warning(capsys):
    # The earlier name still parses (the TTS session sends it as word_timestamps).
    assert _exec._parse_tts_config(("word_boundaries=false",), json_mode=False) == {
        "word_boundaries": "false"
    }
    err = capsys.readouterr().err
    assert "word_boundaries is deprecated; use word_timestamps." in err
    assert not err.lstrip().startswith("{")


def test_parse_tts_config_word_boundaries_warning_is_json_under_json_mode(capsys):
    _exec._parse_tts_config(("word_boundaries=true",), json_mode=True)
    warning = json.loads(capsys.readouterr().err)
    assert warning == {
        "warning": "--tts-config word_boundaries is deprecated; use word_timestamps."
    }


@pytest.mark.parametrize(
    ("timestamps", "boundaries"), [("true", "1"), ("TRUE", "true"), ("0", "False")]
)
def test_parse_tts_config_accepts_both_word_timings_names_that_agree(
    timestamps, boundaries, capsys
):
    pairs = (f"word_timestamps={timestamps}", f"word_boundaries={boundaries}")
    assert _exec._parse_tts_config(pairs, json_mode=False) == {
        "word_timestamps": timestamps,
        "word_boundaries": boundaries,
    }
    assert "deprecated" in capsys.readouterr().err


@pytest.mark.parametrize(("timestamps", "boundaries"), [("true", "false"), ("0", "1")])
def test_parse_tts_config_refuses_word_timings_names_that_disagree(timestamps, boundaries):
    pairs = (f"word_timestamps={timestamps}", f"word_boundaries={boundaries}")
    with pytest.raises(UsageError, match="disagree") as excinfo:
        _exec._parse_tts_config(pairs, json_mode=False)
    assert "pass only word_timestamps" in str(excinfo.value.suggestion)


@pytest.mark.parametrize(
    ("value", "on"),
    [("true", True), (" TRUE ", True), ("1", True), ("false", False), ("0", False), ("x", False)],
)
def test_is_on_reads_boolean_query_values_as_the_server_does(value, on):
    assert _exec._is_on(value) is on
