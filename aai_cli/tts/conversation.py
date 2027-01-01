"""One streaming-TTS session for a whole spoken conversation (`assembly live`).

The service limits how many sessions an account opens per minute, not how many requests a
session carries. A session per sentence runs into that limit (3009) in the middle of an
answer, and pays the connection setup before every sentence.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from aai_cli.core.errors import CLIError
from aai_cli.tts.session import OpenSession, clean_errors, decode_audio_frame

# Takes each PCM chunk as it arrives. Returning False says that no more of this text is
# wanted (a barge-in); any other value, None included, asks for the next chunk.
Sink = Callable[[bytes], bool | None]


class Conversation:
    """Speaks one text after another on a session that stays open in between.

    The service ends a session by itself after two minutes without a frame, after an hour,
    or when it restarts, so a session can be gone by the time the next text comes. Then the
    text is spoken on a new one.
    """

    def __init__(self, open_session: Callable[[], OpenSession]) -> None:
        self._open_session = open_session
        self._session: OpenSession | None = None

    def speak(self, text: str, sink: Sink) -> None:
        """Speak ``text``, handing each PCM chunk to ``sink``; returns when it is all delivered
        or cancelled. A failure on a kept session is tried once more on a new one, unless part
        of the text was already heard."""
        kept = self._session is not None
        heard = False

        def feed(chunk: bytes) -> bool | None:
            nonlocal heard
            heard = True
            return sink(chunk)

        try:
            self._request(text, feed)
        except CLIError:
            if heard or not kept:
                raise
            self._request(text, sink)

    def _request(self, text: str, sink: Sink) -> None:
        """One request on the open session, opening it first if there is none. The session is
        given up on any failure, since what the service still sends on it is unknown."""
        opened = self._session or self._open_session()
        self._session = None
        try:
            with clean_errors():
                _speak_on(opened, text, sink)
        except BaseException:
            opened.close()
            raise
        self._session = opened

    def close(self) -> None:
        """End the session, if one is open. Nothing is owed on it, so the answer is not awaited."""
        if self._session is not None:
            with contextlib.suppress(Exception):
                self._session.send("Terminate")
            self._session.close()
            self._session = None


def _speak_on(opened: OpenSession, text: str, sink: Sink) -> None:
    """Send ``text`` and read until its FlushDone. Once ``sink`` wants no more, send Cancel and
    drop everything up to Cancelled, which is then the only answer the request still gets."""
    opened.request(text)
    end = "FlushDone"
    while (msg := opened.next_frame()).get("type") != end:
        if msg.get("type") == "Audio" and end == "FlushDone":
            wanted = sink(decode_audio_frame(msg))
            if wanted is False:
                opened.send("Cancel")
                end = "Cancelled"
