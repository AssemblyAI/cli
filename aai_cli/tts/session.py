from __future__ import annotations

import base64
import binascii
import collections
import contextlib
import json
import time
from abc import abstractmethod
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlencode

from aai_cli.core import environments
from aai_cli.core import ws as wsutil
from aai_cli.core.errors import APIError, CLIError
from aai_cli.streaming import diagnostics
from aai_cli.tts import audio, text, voices


class SessionLimitError(APIError):
    """No more new sessions this minute; ``retry_after`` is the wait the service names, in s."""

    def __init__(self, message: str, *, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class _WebSocket(Protocol):
    """The slice of a websockets sync connection this module drives — named as a
    Protocol so the untyped library boundary is structurally typed, not opaque."""

    @abstractmethod
    def recv(self, timeout: float | None = None) -> str | bytes:
        """Receive the next text or binary frame."""

    def send(self, data: str, /) -> None:
        """Send a text frame (positional-only: matches ws send(message))."""

    def close(self) -> None:
        """Close the connection."""


# The connect factory: returns a fresh _WebSocket. websockets' real sync client
# matches structurally; tests inject a fake with the same surface.
_Connect = Callable[..., _WebSocket]

# The streaming-TTS server synthesizes at 24 kHz unless a sample_rate is requested,
# and echoes the resolved value back in the Begin frame's configuration. Audio frames
# carry only the PCM payload, so Begin is the single source of truth for the rate; this
# is the fallback if that field is ever absent.
_DEFAULT_SAMPLE_RATE = 24000

# Pause inserted between speaker turns in a multi-voice dialogue, for natural pacing.
_INTER_TURN_SILENCE_SECONDS = 0.25

# The audio encoding the CLI decodes (16-bit little-endian PCM), pinned on every session
# rather than left to the server default, since playback and WAV output assume it.
_ENCODING = "pcm_s16le"

# Requests (Generate + Flush pairs) sent ahead of their FlushDone on one session. The
# docs' recipe for multi-request sessions: bounded, so a long document never arrives as
# one burst (which the server closes with 3010), yet enough to keep synthesis busy.
_MAX_IN_FLIGHT = 3

# The word-timings setting rides under its current name, never the earlier
# ``word_boundaries`` (still accepted as an alias): the server names its word-timings
# frame and Begin keys after the setting a session sends. The CLI reads none of the
# timings, so the value only keeps the server's own default of sending them.
WORD_TIMESTAMPS = "word_timestamps"
WORD_BOUNDARIES = "word_boundaries"
_WORD_TIMESTAMPS_DEFAULT = "true"

# Bound on the wait for each protocol frame. The server streams frames continuously
# while a synthesis is in flight, so a gap this long means it went silent mid-session;
# without a bound, `assembly speak` would hang forever instead of failing cleanly.
_RECV_TIMEOUT_SECONDS = 60.0

# The Error frame's code when the account has opened too many sessions in the last minute.
_TOO_MANY_SESSIONS = 3009


@dataclass(frozen=True)
class SpeakConfig:
    """Per-run TTS parameters. Optional fields are only sent when set, so the
    server applies its own defaults (voice/language/sample_rate) otherwise.

    ``voice`` is a built-in name (``jane``) or any ``voice_id`` (``aai-jane``, a
    UUID, an account voice slug); it rides the URL as ``voice_id`` — the service
    retired the bare ``voice`` parameter (sending it is a 3006 invalid_parameter).
    ``language`` is normalized to the lowercase English name the service takes.
    ``extra`` carries any further query params verbatim (the escape hatch for
    fields the named ones don't cover); the named fields always win a key clash.
    ``word_timestamps`` is always sent: from ``extra`` when given there (its earlier
    name ``word_boundaries`` is sent as ``word_timestamps``), else ``true``."""

    text: str
    voice: str | None = None
    language: str | None = None
    sample_rate: int | None = None
    extra: Mapping[str, str] = field(default_factory=dict[str, str])

    def query_params(self) -> dict[str, str]:
        # extra first so the named fields below override it on a key clash.
        params: dict[str, str] = {str(k): str(v) for k, v in self.extra.items()}
        word_timestamps = _pop_word_timestamps(params)
        if self.voice is not None:
            params["voice_id"] = voices.voice_id(self.voice)
        if self.language is not None:
            params["language"] = voices.language_param(self.language)
        if self.sample_rate is not None:
            params["sample_rate"] = str(self.sample_rate)
        params["encoding"] = _ENCODING
        params[WORD_TIMESTAMPS] = word_timestamps
        return params


def _pop_word_timestamps(params: dict[str, str]) -> str:
    """Take the word-timings setting out of ``params``: ``word_timestamps``, else its
    earlier name ``word_boundaries``, else the default. Both keys are removed, so the
    earlier name never reaches the URL."""
    earlier = params.pop(WORD_BOUNDARIES, _WORD_TIMESTAMPS_DEFAULT)
    return params.pop(WORD_TIMESTAMPS, earlier)


@dataclass(frozen=True)
class SpeakResult:
    """The synthesized audio: raw 16-bit mono PCM plus its sample rate."""

    pcm: bytes
    sample_rate: int
    audio_duration_seconds: float


def is_available() -> bool:
    """True where the active environment has a streaming-TTS host."""
    return bool(environments.active().streaming_tts_host)


def require_available(command: str) -> None:
    """Refuse to run a streaming-TTS command (speak, dub, live) in an environment
    with no TTS host, pointing back at production."""
    if not is_available():
        active = environments.active().name
        raise CLIError(
            f"assembly {command} needs streaming TTS, which the {active} environment lacks.",
            error_type="unsupported_environment",
            exit_code=2,
            suggestion=f"Drop --env (and unset AAI_ENV) to run assembly {command} in "
            f"{environments.DEFAULT_ENV}.",
        )


def ws_url(params: dict[str, str]) -> str:
    """The streaming-TTS socket URL for the active environment, with query params."""
    base = f"wss://{environments.active().streaming_tts_host}/v1/ws"
    return f"{base}?{urlencode(params)}" if params else base


def _pcm_duration_seconds(pcm: bytes | bytearray, sample_rate: int) -> float:
    """Seconds of audio in 16-bit mono PCM: two bytes per sample."""
    return len(pcm) / 2 / sample_rate


def decode_audio_frame(msg: dict[str, object]) -> bytes:
    """The PCM payload of an Audio frame, with a malformed frame (missing or
    undecodable ``audio``) mapped to an APIError that names the defect — not a
    bare KeyError/binascii.Error that surfaces as a cryptic "TTS session failed"."""
    encoded = msg.get("audio")
    if not isinstance(encoded, str):
        raise APIError("TTS service sent an Audio frame without an audio payload.")
    try:
        # validate=True: junk characters must fail loudly, not be silently dropped
        # (the default discards them, corrupting the PCM byte stream).
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise APIError(f"TTS service sent an Audio frame that is not valid base64: {exc}") from exc


def _error_frame_detail(msg: dict[str, object]) -> str:
    """The ``(code): reason`` tail of an Error frame, with an ``unknown`` reason
    fallback so a detail-less frame still yields a non-empty message."""
    return f"({msg.get('error_code', '')}): {msg.get('error') or 'unknown'}"


def _recv_raw(ws: _WebSocket) -> str | bytes:
    """One frame off the socket, with a bounded wait: a server that goes silent
    mid-session (e.g. never sends the final Audio frame) must fail the command,
    not hang it forever on an unbounded recv()."""
    try:
        return ws.recv(timeout=_RECV_TIMEOUT_SECONDS)
    except TimeoutError as exc:
        raise APIError(
            f"TTS service stopped responding (no frame for {_RECV_TIMEOUT_SECONDS:g}s)."
        ) from exc


def _default_connect(
    url: str,
    *,
    additional_headers: dict[str, str],
    max_size: int | None,
    ping_timeout: float | None,
) -> _WebSocket:
    """The real websockets sync client, imported lazily so tests can inject a fake."""
    from websockets.sync.client import connect

    return connect(
        url,
        additional_headers=additional_headers,
        max_size=max_size,
        ping_timeout=ping_timeout,
    )


def _begin_sample_rate(ws: _WebSocket) -> int:
    """Read the server's first frame — Begin, or the Error that replaces it — and
    return the session's sample rate from Begin's echoed configuration."""
    begin = json.loads(_recv_raw(ws))
    begin_type = begin.get("type")
    if begin_type == "Error":
        # The server refused the session and put the reason in the frame — surface it
        # (e.g. a rejected key or an unknown voice_id), rather than discarding it
        # behind a generic "got 'Error'".
        message = f"TTS service rejected the session {_error_frame_detail(begin)}"
        retry_after = begin.get("retry_after_seconds")
        if begin.get("error_code") == _TOO_MANY_SESSIONS and retry_after:
            raise SessionLimitError(message, retry_after=retry_after)
        raise APIError(message)
    if begin_type != "Begin":
        raise APIError(f"TTS service did not start the session (got {begin_type!r}).")
    return int(begin.get("configuration", {}).get("sample_rate", _DEFAULT_SAMPLE_RATE))


@dataclass(frozen=True)
class OpenSession:
    """A session that has begun: its socket, and the sample rate its Begin reported."""

    ws: _WebSocket
    sample_rate: int

    def send(self, kind: str, **fields: str) -> None:
        """Send one client frame."""
        self.ws.send(json.dumps({"type": kind, **fields}))

    def request(self, text: str) -> None:
        """One request: the text, concluded by a Flush (which earns exactly one FlushDone)."""
        self.send("Generate", text=text)
        self.send("Flush")

    def next_frame(self) -> dict[str, object]:
        """The next server frame. An Error frame, which ends the session, is raised."""
        msg: dict[str, object] = json.loads(_recv_raw(self.ws))
        if msg.get("type") == "Error":
            raise APIError(f"TTS error {_error_frame_detail(msg)}")
        return msg

    def close(self) -> None:
        """Close the socket, whatever state it is in."""
        with contextlib.suppress(Exception):
            self.ws.close()


@contextlib.contextmanager
def clean_errors() -> Generator[None]:
    """Map a failure in the middle of a session to a clean CLIError (a rejected key -> exit 4)."""
    try:
        yield
    except (CLIError, KeyboardInterrupt, BrokenPipeError):
        raise  # clean CLI errors, Ctrl-C, and a closed pipe are handled upstream
    except Exception as exc:
        raise wsutil.auth_or_api_error(exc, "TTS session failed") from exc


def _await_termination(opened: OpenSession) -> None:
    """End the session the documented way: Terminate, then read up to Termination."""
    opened.send("Terminate")
    while opened.next_frame().get("type") != "Termination":
        pass


def _run_protocol(
    opened: OpenSession,
    texts: list[str],
    on_warning: Callable[[str], None] | None,
    on_audio: Callable[[bytes, int], None] | None,
) -> list[bytes]:
    """Speak ``texts`` as consecutive requests on one session, then terminate it.

    Requests go out at most ``_MAX_IN_FLIGHT`` ahead of their FlushDone (the next
    is sent as each one completes), which is the docs' multi-request pattern. Each
    decoded Audio chunk is handed to ``on_audio(chunk, sample_rate)`` (when given)
    as it arrives, so a caller can play it immediately; the PCM of each text is still
    accumulated and returned, in order."""
    pending = collections.deque(texts)
    in_flight = 0
    while pending and in_flight < _MAX_IN_FLIGHT:
        opened.request(pending.popleft())
        in_flight += 1

    done: list[bytes] = []
    pcm = bytearray()
    while in_flight:
        msg = opened.next_frame()
        mtype = msg.get("type")
        if mtype == "Audio":
            chunk = decode_audio_frame(msg)
            pcm.extend(chunk)
            if on_audio is not None:
                on_audio(chunk, opened.sample_rate)
        elif mtype == "FlushDone":
            # Exactly one per Flush, in order: every byte of that request is delivered.
            in_flight -= 1
            done.append(bytes(pcm))
            pcm.clear()
            if pending:
                opened.request(pending.popleft())
                in_flight += 1
        elif mtype == "Warning" and on_warning is not None:
            on_warning(str(msg.get("warning", "")))
        # Other frame types (e.g. WordTimestamps, or WordBoundaries from a server that
        # still answers with the earlier names) are ignored, as the protocol requires.

    _await_termination(opened)
    return done


def open_session(api_key: str, config: SpeakConfig, connect: _Connect | None) -> OpenSession:
    """Open a streaming-TTS session configured by ``config`` and read its Begin.
    Connect/session failures map to a clean CLIError (a rejected key -> exit 4)."""
    wsutil.silence_websockets_logging()
    if connect is None:
        connect = _default_connect

    ws = diagnostics.open_authorized_ws(
        connect,
        api_key,
        ws_url(config.query_params()),
        message="Could not connect to the TTS service",
        host=environments.active().streaming_tts_host,
        # Streaming TTS authenticates with the raw API key, not a Bearer token (the
        # AssemblyAI streaming convention the agent-cascade template follows); a
        # Bearer token upgrades fine but is rejected in-band as an Error frame.
        bearer=False,
        max_size=None,  # no frame cap: a synthesis's Audio frames can exceed the 1 MiB default
        # Disable websockets' keepalive pong deadline. A long request can leave the server
        # silent for longer than the default 20s ping_timeout before it streams the first
        # Audio frame; websockets would then close the still-alive connection itself with
        # code 1011 ("keepalive ping timeout"). _RECV_TIMEOUT_SECONDS already bounds server
        # silence per frame, so it is the single liveness authority — pings still flow, but
        # a slow pong no longer kills us.
        ping_timeout=None,
    )
    try:
        with clean_errors():
            return OpenSession(ws, _begin_sample_rate(ws))
    except BaseException:
        with contextlib.suppress(Exception):
            ws.close()
        raise


def _synthesize_texts(
    api_key: str,
    config: SpeakConfig,
    texts: list[str],
    *,
    connect: _Connect | None,
    on_warning: Callable[[str], None] | None,
    on_audio: Callable[[bytes, int], None] | None,
) -> tuple[list[bytes], int]:
    """Speak ``texts`` as consecutive requests on one session: the PCM of each, plus the
    sample rate. Out of new sessions for this minute, it waits once, as long as told."""
    try:
        opened = open_session(api_key, config, connect)
    except SessionLimitError as exc:
        if on_warning is not None:
            on_warning(f"Too many new speech sessions; continuing in {exc.retry_after:g} s.")
        time.sleep(exc.retry_after)
        opened = open_session(api_key, config, connect)
    try:
        with clean_errors():
            return _run_protocol(opened, texts, on_warning, on_audio), opened.sample_rate
    finally:
        opened.close()


def _result(pcm: bytes, sample_rate: int) -> SpeakResult:
    return SpeakResult(pcm, sample_rate, _pcm_duration_seconds(pcm, sample_rate))


def synthesize(
    api_key: str,
    config: SpeakConfig,
    *,
    connect: _Connect | None = None,
    on_warning: Callable[[str], None] | None = None,
    on_audio: Callable[[bytes, int], None] | None = None,
) -> SpeakResult:
    """Open the streaming-TTS socket and synthesize ``config.text`` to PCM.

    ``connect`` defaults to websockets' synchronous client; injectable for tests.
    ``on_audio(chunk, sample_rate)``, when given, receives each PCM chunk as it
    arrives (for incremental playback); the full PCM is still returned regardless.
    """
    spoken, rate = _synthesize_texts(
        api_key, config, [config.text], connect=connect, on_warning=on_warning, on_audio=on_audio
    )
    return _result(b"".join(spoken), rate)


def synthesize_chunked(
    api_key: str,
    config: SpeakConfig,
    *,
    connect: _Connect | None = None,
    on_warning: Callable[[str], None] | None = None,
    on_audio: Callable[[bytes, int], None] | None = None,
) -> SpeakResult:
    """Synthesize ``config.text`` as sentence-packed chunks, each its own request on
    one streaming-TTS session.

    A single Generate holds at most 2000 characters, and the server closes a session
    that receives a whole document as one burst, so a long text (a --url page, a PDF)
    goes out as bounded requests on one socket — the documented multi-request pattern,
    rather than a socket per chunk, which pays the setup each time and runs into the
    per-account new-session limit (3009). Playback starts on the first chunk;
    ``on_audio`` and the returned PCM behave exactly like ``synthesize``.
    """
    chunks = text.chunk_text(config.text)
    if not chunks:
        # Nothing to speak: no session at all, rather than one that synthesizes nothing.
        return SpeakResult(b"", _DEFAULT_SAMPLE_RATE, 0.0)
    spoken, rate = _synthesize_texts(
        api_key, config, chunks, connect=connect, on_warning=on_warning, on_audio=on_audio
    )
    return _result(b"".join(spoken), rate)


def synthesize_turns(
    api_key: str,
    segments: list[tuple[str, str]],
    *,
    language: str | None = None,
    sample_rate: int | None = None,
    connect: _Connect | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> tuple[list[bytes], int]:
    """The PCM of each ``(voice, text)`` turn, in order, plus the sample rate.

    The voice is fixed at connect time, so each voice speaks all its turns on one session, in
    chunks like any long text. A session per turn would run into the per-account new-session
    limit (3009). A caller places the turns by sample position, so all must share one rate.
    """
    turns = [b""] * len(segments)
    rates: set[int] = set()
    for voice in dict.fromkeys(voice for voice, _ in segments):
        chunks = [
            (index, chunk)
            for index, (turn_voice, turn) in enumerate(segments)
            if turn_voice == voice
            for chunk in text.chunk_text(turn)
        ]
        config = SpeakConfig(text="", voice=voice, language=language, sample_rate=sample_rate)
        texts = [chunk for _, chunk in chunks]
        spoken, rate = _synthesize_texts(
            api_key, config, texts, connect=connect, on_warning=on_warning, on_audio=None
        )
        rates.add(rate)
        for (index, _), pcm in zip(chunks, spoken, strict=True):  # pragma: no mutate -- 1 per chunk
            turns[index] += pcm
    if len(rates) > 1:
        raise APIError(f"TTS service returned mixed sample rates ({sorted(rates)}).")
    return turns, next(iter(rates), _DEFAULT_SAMPLE_RATE)


def synthesize_dialogue(
    api_key: str,
    segments: list[tuple[str, str]],
    *,
    language: str | None = None,
    sample_rate: int | None = None,
    connect: _Connect | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> SpeakResult:
    """Synthesize the ``(voice, text)`` turns and join them, with a short silence between
    turns and none at the ends."""
    turns, rate = synthesize_turns(
        api_key,
        segments,
        language=language,
        sample_rate=sample_rate,
        connect=connect,
        on_warning=on_warning,
    )
    return _result(audio.silence(rate, _INTER_TURN_SILENCE_SECONDS).join(turns), rate)
