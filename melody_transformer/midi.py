"""Melody tokens to MIDI: one fixed-length note per token, rests as silence.

Same conventions as `original/text2midi.py` (the course's note-to-MIDI mapping):
pitch classes are placed in the octave above middle C.
"""

from __future__ import annotations

from pathlib import Path

from .data import NOTES, REST

TICKS_PER_NOTE = 480
MIDDLE_C = 60


def to_events(melody: str) -> list[tuple[int, int]]:
    """(MIDI note, start step) for each note; rests advance time without a note."""
    events, step = [], 0
    for ch in melody:
        if ch in NOTES:
            events.append((MIDDLE_C + NOTES.index(ch), step))
            step += 1
        elif ch == REST:
            step += 1
        elif ch != "\n":
            raise ValueError(f"not a melody token: {ch!r}")
    return events


def write_midi(melody: str, path: Path | str) -> None:
    from mido import Message, MetaMessage, MidiFile, MidiTrack

    midi = MidiFile(ticks_per_beat=TICKS_PER_NOTE)
    track = MidiTrack()
    midi.tracks.append(track)
    track.append(Message("program_change", channel=0, program=0, time=0))
    last_end = 0
    for note, step in to_events(melody):
        start = step * TICKS_PER_NOTE
        track.append(Message("note_on", channel=0, note=note, velocity=64, time=start - last_end))
        track.append(Message("note_off", channel=0, note=note, velocity=0, time=TICKS_PER_NOTE))
        last_end = start + TICKS_PER_NOTE
    track.append(MetaMessage("end_of_track", time=0))
    midi.save(str(path))
