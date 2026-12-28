"""Pure text helpers for the cascade: sentence and clause splitting.

Kept Rich-free and dependency-light so the orchestration logic in ``engine`` can
be unit-tested without any I/O. (Conversation-history trimming used to live here as a
client-side sliding window; the live brain now delegates context-window management to
the deepagents ``SummarizationMiddleware`` instead — see :mod:`aai_cli.agent_cascade.brain`.)
"""

from __future__ import annotations

# A reply is spoken sentence-by-sentence so the first audio plays before the whole
# answer is synthesized; a sentence ends at one of these terminators.
_TERMINATORS = ".!?"

# Soft clause separators: a comma/semicolon/colon ends a *speakable* chunk too, but only
# once the pending clause is long enough (see pop_clauses) — flushing "Yes," on its own
# makes choppy TTS. Hard terminators (_TERMINATORS) always end a clause.
_SOFT_SEPARATORS = ",;:"

# The same marks in Japanese and Chinese, which put no space after them.
_WIDE_TERMINATORS = "。！？"
_WIDE_SOFT_SEPARATORS = "、，；"
# What still belongs to the sentence that a wide mark ends: a closing quote or bracket, or
# one more mark ("！？").
_WIDE_TRAILERS = "」』）】”’" + _WIDE_TERMINATORS
# A Japanese or Chinese character says about as much as two or three Latin ones, so a clause
# is worth speaking on its own at fewer characters than ``min_chars``.
_MIN_WIDE_CLAUSE_CHARS = 10


def _is_boundary(text: str, index: int) -> bool:
    """True when the char at ``index`` ends a clause: it is *followed by whitespace*, or it is
    a wide mark and what follows is the next clause.

    End-of-buffer is deliberately NOT a boundary: :func:`pop_clauses` is fed partial streamed
    chunks, so a terminator that merely sits at the current end may be mid-token ("$3." before
    "50" streams in) — flushing it would split a number. The remainder is re-buffered and the
    caller flushes the final tail at end-of-stream, so nothing is lost.
    """
    if index + 1 == len(text):
        return False
    following = text[index + 1]
    if text[index] in _WIDE_TERMINATORS + _WIDE_SOFT_SEPARATORS:
        return following not in _WIDE_TRAILERS
    return following.isspace()


def _ends_sentence(text: str, index: int, char: str) -> bool:
    """True when ``char`` at ``index`` closes a sentence: a terminator at end-of-text or
    followed by whitespace.

    Unlike :func:`_is_boundary` (used for partial streamed chunks), end-of-text *does* close a
    sentence here: :func:`split_sentences` runs on a complete reply, so a trailing terminator is a
    real boundary, not a possibly-mid-token one.
    """
    return char in _TERMINATORS and (index + 1 == len(text) or text[index + 1].isspace())


def pop_clauses(buffer: str, *, min_chars: int) -> tuple[list[str], str]:
    """Pull complete speakable clauses off the front of ``buffer`` for incremental TTS.

    A hard terminator (``.``/``!``/``?``) followed by whitespace always ends a clause; a soft
    separator (``,``/``;``/``:``) ends one only when the clause built since the last boundary is
    at least ``min_chars`` long, so a tiny fragment ("Yes,") isn't synthesized on its own. The
    Japanese and Chinese marks need no whitespace, and their soft ones have their own minimum. A
    terminator at the very end of ``buffer`` is held (it may be mid-token under streaming), so
    returns the flushed clauses (each stripped, never blank) and the still-incomplete remainder
    to keep buffering. The caller flushes the final tail at end-of-stream.
    """
    clauses: list[str] = []
    start = 0
    for index, char in enumerate(buffer):
        is_hard = char in _TERMINATORS + _WIDE_TERMINATORS
        is_soft = char in _SOFT_SEPARATORS + _WIDE_SOFT_SEPARATORS
        if not (is_hard or is_soft) or not _is_boundary(buffer, index):
            continue
        clause = buffer[start : index + 1].strip()
        minimum = _MIN_WIDE_CLAUSE_CHARS if char in _WIDE_SOFT_SEPARATORS else min_chars
        if is_soft and len(clause) < minimum:
            continue  # too short to speak on its own — keep accumulating
        if clause:
            clauses.append(clause)
        start = index + 1
    return clauses, buffer[start:]


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences, each ending in ``.``/``!``/``?``.

    A terminator ends a sentence only when it is the last character or is followed by
    whitespace — so a ``.`` inside a number ("$3.50") or stacked terminators ("..."/"?!")
    don't fragment one spoken sentence into several TTS calls (which both clips audio
    mid-number and writes a space-mangled copy back into the LLM history). A trailing
    fragment with no terminal punctuation is kept, so no text is ever dropped;
    empty/whitespace-only pieces are discarded.
    """
    sentences: list[str] = []
    start = 0
    for index, char in enumerate(text):
        if _ends_sentence(text, index, char):
            # Boundary confirmed (end-of-text or a following space); the slice includes
            # the terminator, so it is never blank after stripping leading whitespace.
            sentences.append(text[start : index + 1].strip())
            start = index + 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences
