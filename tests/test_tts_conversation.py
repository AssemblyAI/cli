"""The speech session `assembly live` keeps for a whole conversation
(aai_cli/tts/conversation.py): one session for every text, Cancel on a barge-in, and a new
session when the old one has ended in a pause."""

from __future__ import annotations

import json

import pytest

from aai_cli.agent_cascade import _io
from aai_cli.agent_cascade.config import CascadeConfig
from aai_cli.agent_cascade.engine import CascadeDeps
from aai_cli.core import config_builder
from aai_cli.core.errors import APIError
from aai_cli.tts import session
from aai_cli.tts.conversation import Conversation
from tests._tts_session_helpers import FakeWS, audio_chunk, begin_frame, flush_done_frame

_CANCELLED = json.dumps({"type": "Cancelled", "audio_duration_seconds": 0.1})
_IDLE = json.dumps({"type": "Error", "error_code": 3006, "error": "idle session closed"})


class _GoneWS(FakeWS):
    """A socket the other side has closed: nothing can be sent on it any more."""

    gone = False

    def send(self, data: str) -> None:
        if self.gone:
            raise ConnectionResetError("connection lost")
        super().send(data)


def _conversation(*sockets: FakeWS) -> tuple[Conversation, list[FakeWS]]:
    """A conversation whose sessions are ``sockets``, in order, and the ones not opened yet."""
    left = list(sockets)
    return Conversation(lambda: session.OpenSession(left.pop(0), 24000)), left


def _types(ws: FakeWS) -> list[object]:
    return [message["type"] for message in ws.sent]


def test_live_speaks_a_whole_conversation_on_one_session(monkeypatch):
    # GIVEN the real speech leg of `assembly live` on a fake socket
    ws = FakeWS(
        [
            begin_frame(),
            audio_chunk(b"\x01\x01"),
            audio_chunk(b"\x02\x02"),
            flush_done_frame(),
            audio_chunk(b"\x03\x03"),
            flush_done_frame(),
        ]
    )
    urls: list[str] = []
    monkeypatch.setattr(session, "_default_connect", lambda url, **k: urls.append(url) or ws)
    merged = config_builder.merge_streaming_params(
        flags={"sample_rate": 16000, "speech_model": "u3-rt-pro"}
    )
    deps = CascadeDeps.real(
        "k",
        CascadeConfig(voice="mary", language="fr", tts_extra={"chunk_size_ms": "100"}),
        audio=[],
        stt_params=config_builder.construct_streaming_params(merged),
    )
    frames: list[bytes] = []
    # WHEN it speaks two sentences and the conversation ends
    deps.synthesize("One.", frames.append)
    first = list(frames)
    deps.synthesize("Two.", frames.append)
    deps.close()
    # THEN both went out on the one session, with the settings of the conversation
    assert len(urls) == 1
    settings = ("voice_id=aai-mary", "language=french", "chunk_size_ms=100")
    assert all(setting in urls[0] for setting in settings)
    assert f"sample_rate={_io.TTS_SAMPLE_RATE}" in urls[0]  # the rate the player is opened at
    assert ws.sent == [
        {"type": "Generate", "text": "One."},
        {"type": "Flush"},
        {"type": "Generate", "text": "Two."},
        {"type": "Flush"},
        {"type": "Terminate"},
    ]
    # AND every chunk was handed over, each sentence before the next one started
    assert first == [b"\x01\x01", b"\x02\x02"]
    assert frames == [b"\x01\x01", b"\x02\x02", b"\x03\x03"]
    assert ws.closed is True


@pytest.mark.parametrize(
    "late",
    [
        pytest.param([audio_chunk(b"\x02\x02")], id="audio-on-its-way"),
        pytest.param([audio_chunk(b"\x02\x02"), flush_done_frame()], id="text-already-finished"),
    ],
)
def test_a_barge_in_cancels_the_text_and_keeps_the_session(late):
    # GIVEN a session on which the first text is still being delivered
    ws = FakeWS(
        [audio_chunk(b"\x01\x01"), *late, _CANCELLED, audio_chunk(b"\x03\x03"), flush_done_frame()]
    )
    conversation, _ = _conversation(ws)
    heard: list[bytes] = []
    # WHEN the listener wants no more after the first chunk
    conversation.speak("Old.", lambda chunk: heard.append(chunk) or False)
    # THEN the rest is cancelled once and dropped
    assert _types(ws) == ["Generate", "Flush", "Cancel"]
    assert heard == [b"\x01\x01"]
    # AND the next text is spoken on the same session
    conversation.speak("New.", heard.append)
    assert heard == [b"\x01\x01", b"\x03\x03"]
    assert ws.closed is False


@pytest.mark.parametrize("sendable", [True, False], ids=["error-frame", "connection-lost"])
def test_a_session_that_ended_in_a_pause_is_replaced(sendable):
    # GIVEN a kept session that the service has ended since the last text
    old = _GoneWS([audio_chunk(b"\x01\x01"), flush_done_frame(), _IDLE])
    new = FakeWS([audio_chunk(b"\x02\x02"), flush_done_frame()])
    conversation, _ = _conversation(old, new)
    heard: list[bytes] = []
    conversation.speak("One.", heard.append)
    old.gone = not sendable
    # WHEN the next text comes
    conversation.speak("Two.", heard.append)
    # THEN it is spoken once, on a new session
    assert heard == [b"\x01\x01", b"\x02\x02"]
    assert new.sent[0] == {"type": "Generate", "text": "Two."}
    assert (old.closed, new.closed) == (True, False)


def test_a_text_that_was_partly_heard_is_not_spoken_again():
    # GIVEN a kept session that fails in the middle of the second text
    old = FakeWS([flush_done_frame(), audio_chunk(b"\x01\x01"), _IDLE])
    new = FakeWS([audio_chunk(b"\x02\x02"), flush_done_frame()])
    conversation, left = _conversation(old, new)
    heard: list[bytes] = []
    conversation.speak("One.", heard.append)
    # WHEN that text is spoken THEN the failure is reported
    with pytest.raises(APIError, match="idle session closed"):
        conversation.speak("Two.", heard.append)
    assert (heard, left, old.closed) == ([b"\x01\x01"], [new], True)
    # AND the text after it gets a new session
    conversation.speak("Three.", heard.append)
    assert heard == [b"\x01\x01", b"\x02\x02"]


def test_a_failure_on_a_new_session_is_not_tried_again():
    # GIVEN a first session whose connection drops (an exhausted FakeWS raises IndexError)
    conversation, left = _conversation(FakeWS([]), FakeWS([flush_done_frame()]))
    # WHEN the first text is spoken THEN the failure is a clean error, on one session
    with pytest.raises(APIError, match="TTS session failed: pop from empty list"):
        conversation.speak("One.", lambda chunk: None)
    assert len(left) == 1


def test_close_ends_the_session_once():
    ws = _GoneWS([flush_done_frame()])
    conversation, _ = _conversation(ws)
    conversation.close()  # nothing open yet
    conversation.speak("One.", lambda chunk: None)
    conversation.close()
    conversation.close()
    assert _types(ws) == ["Generate", "Flush", "Terminate"]
    assert ws.closed is True


def test_close_of_a_lost_connection_is_quiet():
    ws = _GoneWS([flush_done_frame()])
    conversation, _ = _conversation(ws)
    conversation.speak("One.", lambda chunk: None)
    ws.gone = True
    conversation.close()
    assert ws.closed is True
