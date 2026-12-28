from __future__ import annotations

import json
import re
import signal
from typing import Literal

import pytest
from typer.testing import CliRunner

from aai_cli.core import config
from aai_cli.main import app
from aai_cli.tts import session
from tests._tts_session_helpers import use_no_tts_production

# `speak` is sandbox-only and runs under `--sandbox`, which the root callback gates
# on an AssemblyAI login — run the whole module as an employee.
pytestmark = pytest.mark.usefixtures("internal_profile")

runner = CliRunner()


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "resolve_api_key", lambda **_: "test-key")


class _FakePlayer:
    """A no-op stand-in for audio.PcmPlayer: records the chunks fed to it instead
    of opening a real output device (none exists on a headless CI box)."""

    def __init__(self) -> None:
        self.fed: list[tuple[bytes, int]] = []

    def __enter__(self) -> _FakePlayer:
        return self

    def __exit__(self, *_exc: object) -> Literal[False]:
        return False

    def feed(self, pcm: bytes, sample_rate: int) -> None:
        self.fed.append((pcm, sample_rate))


@pytest.fixture
def fake_synthesize(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    def _fake(api_key, cfg, *, connect=None, on_warning=None, on_audio=None):
        calls["api_key"] = api_key
        calls["cfg"] = cfg
        return session.SpeakResult(
            pcm=b"\x01\x02\x03\x04", sample_rate=24000, audio_duration_seconds=0.123456
        )

    monkeypatch.setattr(session, "synthesize_chunked", _fake)
    return calls


def test_env_without_tts_host_is_rejected(monkeypatch):
    use_no_tts_production(monkeypatch)
    result = runner.invoke(app, ["speak", "Hello"])
    assert result.exit_code == 2
    # Rich wraps the error at 80 columns, so compare whitespace-normalized.
    output = " ".join(result.output.split())
    assert "assembly speak needs streaming TTS" in output
    assert "to run assembly speak in production" in output


def test_plays_audio_by_default(monkeypatch):
    # Default (no --out): each audio frame is streamed to the speaker as it arrives,
    # via PcmPlayer.feed, rather than buffered and played at the end. The fake
    # synthesize plays one frame back through the wired on_audio callback.
    player = _FakePlayer()
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.PcmPlayer", lambda **_: player)
    captured: list[session.SpeakConfig] = []

    def _fake(api_key, cfg, *, connect=None, on_warning=None, on_audio=None):
        captured.append(cfg)
        assert on_audio is not None
        on_audio(b"\x01\x02\x03\x04", 24000)  # the server emitting one Audio frame
        return session.SpeakResult(
            pcm=b"\x01\x02\x03\x04", sample_rate=24000, audio_duration_seconds=0.1
        )

    monkeypatch.setattr(session, "synthesize_chunked", _fake)
    result = runner.invoke(app, ["--sandbox", "speak", "Hello there"])
    assert result.exit_code == 0
    # The frame reached the speaker (chunk + the server's reported rate), proving the
    # on_audio=player.feed wiring — not a buffered play_pcm at the end.
    assert player.fed == [(b"\x01\x02\x03\x04", 24000)]
    assert captured[0].text == "Hello there"
    # No --voice given -> single-voice path falls back to the default "jane".
    assert captured[0].voice == "jane"
    # Human summary (stderr) reports the default "played" disposition.
    assert "played" in result.stderr
    assert "saved to" not in result.stderr


def test_single_voice_server_warning_is_surfaced(monkeypatch):
    # A Warning frame during single-voice synthesis is surfaced through the wired
    # on_warning callback; in --json mode it ships as its own {"warning": …} object.
    def _fake(api_key, cfg, *, connect=None, on_warning=None, on_audio=None):
        assert on_warning is not None
        on_warning("slow synthesis")
        return session.SpeakResult(pcm=b"", sample_rate=24000, audio_duration_seconds=0.0)

    monkeypatch.setattr(session, "synthesize_chunked", _fake)
    result = runner.invoke(app, ["--sandbox", "speak", "Hi", "--json"])
    assert result.exit_code == 0
    warning = next(json.loads(line) for line in result.stderr.splitlines() if line.startswith("{"))
    assert warning["warning"] == "slow synthesis"


def test_out_writes_wav_and_does_not_play(monkeypatch, tmp_path, fake_synthesize):
    monkeypatch.setattr(
        "aai_cli.commands.speak._exec.audio.play_pcm",
        lambda *a, **k: pytest.fail("should not play when --out is given"),
    )
    written: dict = {}
    monkeypatch.setattr(
        "aai_cli.commands.speak._exec.audio.write_wav",
        lambda path, pcm, rate: written.update(path=path, pcm=pcm, rate=rate),
    )
    out = tmp_path / "x.wav"
    result = runner.invoke(app, ["--sandbox", "speak", "Hi", "--out", str(out)])
    assert result.exit_code == 0
    assert written["pcm"] == b"\x01\x02\x03\x04"
    assert str(written["path"]) == str(out)
    # Human summary (stderr) reports the file disposition, not "played".
    assert "saved to" in result.stderr
    assert "played" not in result.stderr


def test_url_reads_web_page_aloud(monkeypatch, fake_synthesize):
    # --url fetches a page and narrates its extracted main text.
    from aai_cli.core import webpage

    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    monkeypatch.setattr(
        webpage,
        "fetch_article",
        lambda url: webpage.Article(text="The article body.", title="Headline", url=url),
    )
    result = runner.invoke(app, ["--sandbox", "speak", "--url", "https://example.com/post"])
    assert result.exit_code == 0
    assert fake_synthesize["cfg"].text == "The article body."


def test_long_text_goes_through_the_chunked_session(monkeypatch):
    # _speak_single hands the whole text to synthesize_chunked, which splits it into
    # bounded requests on one session (see test_tts_session) — the long --url/PDF case.
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.PcmPlayer", lambda **_: _FakePlayer())
    spoken: list[str] = []

    def _fake(api_key, cfg, *, connect=None, on_warning=None, on_audio=None):
        spoken.append(cfg.text)
        return session.SpeakResult(pcm=b"\x01\x02", sample_rate=24000, audio_duration_seconds=0.0)

    monkeypatch.setattr(session, "synthesize_chunked", _fake)
    result = runner.invoke(app, ["--sandbox", "speak", "First. Second. Third."])
    assert result.exit_code == 0
    assert spoken == ["First. Second. Third."]


def test_url_and_text_argument_are_mutually_exclusive(monkeypatch):
    result = runner.invoke(
        app, ["--sandbox", "speak", "Hello", "--url", "https://example.com/post"]
    )
    assert result.exit_code == 2
    # Both conflicting inputs are named so the fix is unambiguous.
    assert "the text argument" in result.output
    assert "--url" in result.output


def test_installs_sigterm_handler_around_synthesis(monkeypatch):
    captured: dict[str, object] = {}

    def fake_single(*a, **k):
        captured["handler"] = signal.getsignal(signal.SIGTERM)

    monkeypatch.setattr("aai_cli.commands.speak._exec._speak_single", fake_single)
    result = runner.invoke(app, ["--sandbox", "speak", "Hi"])
    assert result.exit_code == 0
    handler = captured["handler"]
    # During synthesis/playback, SIGTERM maps to KeyboardInterrupt — the same abort
    # path as Ctrl-C; without the wrapper this would be the default, non-callable SIG_DFL.
    assert callable(handler)
    with pytest.raises(KeyboardInterrupt):
        handler(signal.SIGTERM, None)


def test_reads_text_from_stdin_when_arg_omitted(monkeypatch, fake_synthesize):
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(app, ["--sandbox", "speak"], input="piped text\n")
    assert result.exit_code == 0
    assert fake_synthesize["cfg"].text == "piped text"


def test_empty_text_is_a_usage_error(monkeypatch):
    # No arg and empty stdin -> usage error, before any synthesis.
    result = runner.invoke(app, ["--sandbox", "speak"], input="")
    assert result.exit_code == 2
    assert "No text to speak" in result.output


def test_blank_arg_does_not_fall_back_to_stdin(monkeypatch):
    # A blank argument is a usage error; stdin is only read when the arg is omitted
    # entirely, so an explicit empty arg must NOT silently pull from the pipe.
    result = runner.invoke(app, ["--sandbox", "speak", "   "], input="from stdin")
    assert result.exit_code == 2
    assert "No text to speak" in result.output


def test_voice_and_language_flow_into_config(monkeypatch, fake_synthesize):
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(
        app, ["--sandbox", "speak", "Hi", "--voice", "jane", "--language", "English"]
    )
    assert result.exit_code == 0
    cfg = fake_synthesize["cfg"]
    assert cfg.voice == "jane"
    assert cfg.language == "English"
    assert cfg.query_params() == {
        "voice_id": "aai-jane",
        "language": "english",
        "encoding": "pcm_s16le",
        "word_timestamps": "true",
    }


@pytest.mark.parametrize("language", ["ja", "JA", "Japanese"])
def test_language_reaches_the_service_by_name(fake_synthesize, language):
    # GIVEN the service takes a language's lowercase English name and refuses its code
    # WHEN the language is given as a code or as a name
    result = runner.invoke(app, ["--sandbox", "speak", "こんにちは", "--language", language])

    # THEN the session asks for the name
    assert result.exit_code == 0
    assert fake_synthesize["cfg"].query_params()["language"] == "japanese"


def test_without_language_the_voice_speaks_its_own(fake_synthesize):
    # GIVEN a voice whose own language is not English
    # WHEN no --language is given
    result = runner.invoke(
        app, ["--sandbox", "speak", "Hola", "--voice", "aai-antonioluis", "--json"]
    )

    # THEN no language is sent, so the service takes the voice's own
    assert result.exit_code == 0
    assert "language" not in fake_synthesize["cfg"].query_params()
    assert json.loads(result.stdout)["language"] is None


def test_default_voice_is_jane_in_every_language(monkeypatch, fake_synthesize):
    # Every built-in voice speaks every language: --language only sets the language.
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(app, ["--sandbox", "speak", "Ciao", "--language", "it"])
    assert result.exit_code == 0
    cfg = fake_synthesize["cfg"]
    assert cfg.voice == "jane"
    assert cfg.query_params()["language"] == "italian"


def test_explicit_voice_beats_the_language_default(monkeypatch, fake_synthesize):
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(
        app, ["--sandbox", "speak", "Bonjour", "--voice", "jane", "--language", "French"]
    )
    assert result.exit_code == 0
    # A chosen voice is sent as given, whatever the language.
    assert fake_synthesize["cfg"].voice == "jane"


def test_json_mode_emits_metadata_object_on_stdout(monkeypatch):
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    # 5926 bytes of 16-bit mono PCM at 24 kHz is 5926/2/24000 = 0.12345833…s — a value
    # with >3 decimals so the round-to-3 in the summary is actually exercised. The fake
    # reports the matching duration; synthesize_chunked recomputes it from the PCM anyway.
    pcm = b"\x00" * 5926

    def _fake(api_key, cfg, *, connect=None, on_warning=None, on_audio=None):
        return session.SpeakResult(pcm=pcm, sample_rate=24000, audio_duration_seconds=0.12345833)

    monkeypatch.setattr(session, "synthesize_chunked", _fake)
    result = runner.invoke(app, ["--sandbox", "speak", "Hi", "--voice", "jane", "--json"])
    assert result.exit_code == 0
    # The behavioral split: --json yields a parseable object, not human prose.
    payload = json.loads(result.stdout.strip())
    assert payload["voice"] == "jane"
    assert payload["sample_rate"] == 24000
    assert payload["bytes"] == 5926
    # Duration is rounded to 3 decimals (0.12345833… -> 0.123, not 0.1235).
    assert payload["audio_duration_seconds"] == 0.123
    # No --out -> the reported path is null, not the string "None".
    assert payload["out"] is None


def test_human_mode_keeps_stdout_clean(monkeypatch, fake_synthesize):
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(app, ["--sandbox", "speak", "Hi"])
    assert result.exit_code == 0
    # Human summary goes to stderr; stdout stays empty (audio went to the speaker).
    assert result.stdout.strip() == ""


@pytest.fixture
def fake_dialogue(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    def _fake(api_key, segments, *, language=None, sample_rate=None, connect=None, on_warning=None):
        calls["segments"] = segments
        calls["language"] = language
        return session.SpeakResult(
            pcm=b"\x01\x02", sample_rate=24000, audio_duration_seconds=1.23456
        )

    monkeypatch.setattr(session, "synthesize_dialogue", _fake)
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    return calls


def test_labeled_stdin_uses_dialogue_path_with_default_rotation(fake_dialogue):
    text = "Speaker A: Hello there.\nSpeaker B: Hi.\nSpeaker A: Bye."
    result = runner.invoke(app, ["--sandbox", "speak"], input=text)
    assert result.exit_code == 0
    # Labels stripped; consecutive A turns are NOT merged (B between); voices rotate.
    assert fake_dialogue["segments"] == [
        ("jane", "Hello there."),
        ("michael", "Hi."),
        ("jane", "Bye."),
    ]


def test_dialogue_rotation_is_the_same_in_every_language(fake_dialogue):
    # Every built-in voice speaks French, so speakers still rotate through distinct voices.
    text = "Speaker A: Bonjour.\nSpeaker B: Salut."
    result = runner.invoke(app, ["--sandbox", "speak", "--language", "French"], input=text)
    assert result.exit_code == 0
    assert fake_dialogue["segments"] == [("jane", "Bonjour."), ("michael", "Salut.")]
    assert fake_dialogue["language"] == "French"


def test_speaker_voice_override_is_applied(fake_dialogue):
    text = "Speaker A: One.\nSpeaker B: Two."
    result = runner.invoke(
        app, ["--sandbox", "speak", "--voice", "A=vera", "--voice", "B=paul"], input=text
    )
    assert result.exit_code == 0
    assert fake_dialogue["segments"] == [("vera", "One."), ("paul", "Two.")]


def test_bare_voice_in_dialogue_mode_is_ignored_with_a_note(fake_dialogue):
    text = "Speaker A: One.\nSpeaker B: Two."
    result = runner.invoke(app, ["--sandbox", "speak", "--voice", "mary"], input=text)
    assert result.exit_code == 0
    # The rotation still drives voices (bare voice ignored)...
    assert fake_dialogue["segments"] == [("jane", "One."), ("michael", "Two.")]
    # ...and the user is told why, pointed at the per-speaker form.
    assert "A=NAME" in result.stderr
    # The human note reports the speaker count, pinning len(speakers) in _emit_multi.
    assert "2 voices" in result.stderr


def test_dialogue_json_reports_speaker_voice_map(fake_dialogue):
    text = "Speaker A: One.\nSpeaker B: Two."
    result = runner.invoke(app, ["--sandbox", "speak", "--json"], input=text)
    assert result.exit_code == 0
    payload = json.loads(result.stdout.strip())
    assert payload["mode"] == "multi"
    assert payload["speakers"] == {"A": "jane", "B": "michael"}
    assert payload["segments"] == 2
    assert payload["sample_rate"] == 24000
    # 1.23456 rounded to 3 decimals -> pins the round(...) precision in _emit_multi.
    assert payload["audio_duration_seconds"] == 1.235


def test_dialogue_json_out_path_is_reported(fake_dialogue, monkeypatch, tmp_path):
    # With --out, the multi JSON reports the file path (not null) — pins the
    # `str(out) if out is not None else None` branch in _emit_multi.
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.write_wav", lambda *a, **k: None)
    out = tmp_path / "dialogue.wav"
    text = "Speaker A: One.\nSpeaker B: Two."
    result = runner.invoke(app, ["--sandbox", "speak", "--out", str(out), "--json"], input=text)
    assert result.exit_code == 0
    payload = json.loads(result.stdout.strip())
    assert payload["out"] == str(out)


def test_empty_speaker_labels_raises_usage_error():
    # Speaker-labeled input with no spoken text: detected as labeled, parses to zero
    # segments, and raises the usage error before any synthesis.
    result = runner.invoke(app, ["--sandbox", "speak"], input="Speaker A:\nSpeaker B:")
    assert result.exit_code == 2
    assert "No text to speak" in result.output
    assert "speaker labels" in result.output


def test_unlabeled_text_still_uses_single_voice_path(fake_synthesize, monkeypatch):
    # A bare --voice still selects the single-voice voice for ordinary prose.
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(app, ["--sandbox", "speak", "Just prose.", "--voice", "mary"])
    assert result.exit_code == 0
    assert fake_synthesize["cfg"].voice == "mary"
    assert fake_synthesize["cfg"].text == "Just prose."
    # No SPEAKER=VOICE mappings were given, so no "Ignoring" warning fires.
    assert "Ignoring" not in result.stderr


def test_speaker_mappings_on_unlabeled_input_warn_not_silently_drop(fake_synthesize, monkeypatch):
    # The mirror of the bare-voice-in-dialogue note: SPEAKER=VOICE mappings can't
    # apply to plain prose, and the user is told instead of the flag vanishing.
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(app, ["--sandbox", "speak", "Just prose.", "--voice", "A=vera"])
    assert result.exit_code == 0
    assert "Ignoring --voice SPEAKER=VOICE mappings" in result.stderr
    assert "no speaker labels" in result.stderr
    # Synthesis still ran with the default voice (the mapping never applies).
    assert fake_synthesize["cfg"].voice == "jane"


def test_speaker_mappings_warning_is_structured_in_json_mode(fake_synthesize, monkeypatch):
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(
        app, ["--sandbox", "speak", "Just prose.", "--voice", "A=vera", "--json"]
    )
    assert result.exit_code == 0
    # In --json mode the warning is its own {"warning": …} object on stderr, never
    # a bare human line that would corrupt a machine-readable stream.
    warning = next(json.loads(line) for line in result.stderr.splitlines() if line.startswith("{"))
    assert "no speaker labels" in warning["warning"]


def test_sample_rate_must_be_positive():
    result = runner.invoke(app, ["--sandbox", "speak", "Hi", "--sample-rate", "0"])
    assert result.exit_code == 2
    # CI forces color on (Rich under GITHUB_ACTIONS), interleaving style codes
    # mid-message, so assert on the color-free render (see test_help_rendering.py).
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--sample-rate" in plain


def test_sample_rate_floor_accepts_one(fake_synthesize, monkeypatch):
    # min=1 exactly: 1 Hz is degenerate but valid (the server enforces its own floor).
    monkeypatch.setattr("aai_cli.commands.speak._exec.audio.play_pcm", lambda *a, **k: None)
    result = runner.invoke(app, ["--sandbox", "speak", "Hi", "--sample-rate", "1"])
    assert result.exit_code == 0
    assert fake_synthesize["cfg"].sample_rate == 1
