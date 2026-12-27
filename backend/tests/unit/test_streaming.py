"""Streaming: the USED marker line is never shown, even when it arrives split across pieces."""

from app.rag import NOT_FOUND
from app.streaming import MarkerFilter, parse_final


def stream_through(pieces: list[str]) -> tuple[str, str]:
    """Feed pieces like a model stream would; return (text shown to the user, everything the model wrote)."""
    marker_filter = MarkerFilter()
    shown = "".join(marker_filter.feed(p) for p in pieces) + marker_filter.flush()
    return shown, marker_filter.full


def test_marker_split_across_pieces_is_never_shown() -> None:
    shown, full = stream_through(["They go to ", "quarantine.\nUS", "ED: 1, 3"])

    assert shown.strip() == "They go to quarantine."
    assert full.endswith("USED: 1, 3")


def test_text_without_a_marker_is_shown_in_full() -> None:
    shown, _ = stream_through(["Short answer", " with no marker."])

    assert shown == "Short answer with no marker."


def test_the_word_used_inside_an_answer_is_not_the_marker() -> None:
    shown, full = stream_through(["The tools used: calipers and gauges.", "\nUSED: 2"])

    assert shown.strip() == "The tools used: calipers and gauges."
    assert parse_final(full) == ("The tools used: calipers and gauges.", [2])


def test_parse_final_reads_chunk_numbers_in_any_format() -> None:
    assert parse_final("Answer.\nUSED: 1, 3") == ("Answer.", [1, 3])
    assert parse_final("Answer.\nUSED: [2]") == ("Answer.", [2])
    assert parse_final(f"{NOT_FOUND}\nUSED:") == (NOT_FOUND, [])
    assert parse_final("No marker at all.") == ("No marker at all.", [])  # no line -> no citations, not a guess
