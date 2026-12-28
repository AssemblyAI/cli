from __future__ import annotations

import json

import pytest

from aai_cli.core.errors import APIError
from aai_cli.tts import session
from tests._tts_session_helpers import FakeWS, audio_chunk, begin_frame, flush_done_frame


def test_synthesize_dialogue_concatenates_segments_with_silence():
    # One fresh fake socket per voice; record the voice each connection requested.
    sockets = [
        FakeWS([begin_frame(sample_rate=24000), audio_chunk(b"\xaa\xbb"), flush_done_frame()]),
        FakeWS([begin_frame(sample_rate=24000), audio_chunk(b"\xcc\xdd"), flush_done_frame()]),
    ]
    urls: list[str] = []

    def _connect(url: str, **_kwargs):
        urls.append(url)
        return sockets.pop(0)

    result = session.synthesize_dialogue(
        "k",
        [("jane", "Hello."), ("michael", "Hi.")],
        language="English",
        connect=_connect,
    )
    # Each voice connected on its own.
    assert "voice_id=aai-jane" in urls[0]
    assert "voice_id=aai-michael" in urls[1]
    # 0.25 s of silence (24000 * 0.25 * 2 = 12000 zero bytes) sits BETWEEN the two
    # segments' PCM, with none at the ends.
    gap = b"\x00" * 12000
    assert result.pcm == b"\xaa\xbb" + gap + b"\xcc\xdd"
    assert result.sample_rate == 24000
    # Pin the duration formula (len/2/rate) so its operators survive the mutation gate.
    assert result.audio_duration_seconds == pytest.approx(len(result.pcm) / 2 / 24000)


def test_synthesize_dialogue_single_segment_has_no_silence():
    ws = FakeWS([begin_frame(sample_rate=24000), audio_chunk(b"\x01\x02"), flush_done_frame()])
    result = session.synthesize_dialogue("k", [("jane", "Hi.")], connect=lambda *a, **k: ws)
    assert result.pcm == b"\x01\x02"  # no leading/trailing pad


def test_synthesize_dialogue_uses_server_sample_rate():
    # A non-default server rate must flow into the result (proving the per-segment
    # rate is read, not left at the default) and into the duration denominator.
    ws = FakeWS([begin_frame(sample_rate=16000), audio_chunk(b"\x01\x02"), flush_done_frame()])
    result = session.synthesize_dialogue("k", [("jane", "Hi.")], connect=lambda *a, **k: ws)
    assert result.sample_rate == 16000
    assert result.audio_duration_seconds == pytest.approx(2 / 2 / 16000)


def test_synthesize_dialogue_empty_segments_returns_silent_default():
    # No segments -> no audio at the default rate, and no crash. connect is omitted
    # entirely: the loop body never runs, so no connection is ever attempted.
    result = session.synthesize_dialogue("k", [])
    assert result.pcm == b""
    assert result.sample_rate == 24000
    assert result.audio_duration_seconds == 0.0


def _socket(*pcm: bytes, sample_rate: int = 24000) -> FakeWS:
    """A session that answers its requests with one Audio frame each, in order."""
    frames = [begin_frame(sample_rate=sample_rate)]
    for chunk in pcm:
        frames += [audio_chunk(chunk), flush_done_frame()]
    return FakeWS(frames)


def _spoken(ws: FakeWS) -> list[object]:
    return [message["text"] for message in ws.sent if message["type"] == "Generate"]


def test_synthesize_dialogue_speaks_all_turns_of_a_voice_on_one_session():
    # GIVEN four turns of two voices: a session per turn would count four times against the
    # account's new sessions per minute (5 on a free plan)
    jane, michael = _socket(b"\x01\x01", b"\x03\x03"), _socket(b"\x02\x02", b"\x04\x04")
    sockets = [jane, michael]
    urls: list[str] = []

    def _connect(url: str, **_kwargs):
        urls.append(url)
        return sockets.pop(0)

    # WHEN they are spoken
    result = session.synthesize_dialogue(
        "k",
        [("jane", "One."), ("michael", "Two."), ("jane", "Three."), ("michael", "Four.")],
        language="French",
        sample_rate=8000,
        connect=_connect,
    )
    # THEN each voice has one session, with the settings of the run
    assert ["voice_id=aai-jane" in url for url in urls] == [True, False]
    assert all("language=french" in url and "sample_rate=8000" in url for url in urls)
    assert _spoken(jane) == ["One.", "Three."]
    assert _spoken(michael) == ["Two.", "Four."]
    # AND the audio is back in the order of the conversation
    gap = b"\x00" * 12000
    assert result.pcm == gap.join([b"\x01\x01", b"\x02\x02", b"\x03\x03", b"\x04\x04"])


def test_synthesize_dialogue_splits_a_long_turn():
    # GIVEN a turn over the 2000 characters a single Generate may hold
    turn = "This is one sentence of a long answer in a meeting. " * 45
    ws = _socket(*[bytes([i, i]) for i in range(1, 6)])
    # WHEN it is spoken
    result = session.synthesize_dialogue("k", [("jane", turn)], connect=lambda *a, **k: ws)
    # THEN it goes out as several requests that lose nothing, and its audio has no gaps
    chunks = [str(chunk) for chunk in _spoken(ws)]
    assert len(chunks) == 5
    assert max(len(chunk) for chunk in chunks) <= 500
    assert " ".join(chunks) == turn.strip()
    assert result.pcm == b"\x01\x01\x02\x02\x03\x03\x04\x04\x05\x05"


def test_synthesize_turns_refuses_mixed_sample_rates():
    # Turns are placed by sample position, so two rates would shift the timing unnoticed.
    sockets = [_socket(b"\x01\x01", sample_rate=16000), _socket(b"\x02\x02", sample_rate=8000)]
    with pytest.raises(APIError, match=r"mixed sample rates \(\[8000, 16000\]\)"):
        session.synthesize_turns(
            "k", [("jane", "One."), ("michael", "Two.")], connect=lambda *a, **k: sockets.pop(0)
        )


def test_synthesize_turns_passes_warnings_on():
    # GIVEN a session that sends a warning
    ws = FakeWS(
        [begin_frame(), json.dumps({"type": "Warning", "warning": "slow"}), flush_done_frame()]
    )
    warnings: list[str] = []
    # WHEN a turn is spoken on it
    session.synthesize_turns(
        "k", [("jane", "Hi.")], connect=lambda *a, **k: ws, on_warning=warnings.append
    )
    # THEN the caller hears about it
    assert warnings == ["slow"]
