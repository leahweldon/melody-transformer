"""Convert single-octave melody tokens to MIDI.

The melody token format and MIDI conventions follow the course utility
attributed to Giovanni Di Liberto.
"""

from pathlib import Path
import argparse

from mido import Message, MetaMessage, MidiFile, MidiTrack

NOTE_TOKENS = "CcDdEFfGgAaB"
VALID_TOKENS = set(NOTE_TOKENS) | {"R"}
TICKS_PER_NOTE = 480


def decode_line(line):
    if not line:
        return ""
    if all(token in VALID_TOKENS for token in line):
        return line
    candidates = []
    for offset in (1, 2):
        decoded = "".join(chr(ord(token) - offset) if token.isalpha() else token for token in line)
        if all(token in VALID_TOKENS for token in decoded):
            candidates.append(decoded)
    if len(candidates) != 1:
        raise ValueError("Cannot uniquely decode a melody line into note/rest tokens")
    return candidates[0]


def decode_melody(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Melody contains no tokens")
    return "\n".join(decode_line(line) for line in lines)


def write_midi(melody, path):
    midi = MidiFile(ticks_per_beat=TICKS_PER_NOTE)
    track = MidiTrack()
    midi.tracks.append(track)
    track.append(Message("program_change", channel=0, program=0, time=0))
    pending_ticks = 0
    for token in melody:
        if token == "\n":
            continue
        if token == "R":
            pending_ticks += TICKS_PER_NOTE
            continue
        if token not in VALID_TOKENS:
            raise ValueError(f"Invalid melody token: {token!r}")
        note_number = 60 + NOTE_TOKENS.index(token)
        track.append(Message("note_on", channel=0, note=note_number, velocity=64, time=pending_ticks))
        track.append(Message("note_off", channel=0, note=note_number, velocity=0, time=TICKS_PER_NOTE))
        pending_ticks = 0
    track.append(MetaMessage("end_of_track", time=pending_ticks))
    midi.save(str(path))


def main():
    parser = argparse.ArgumentParser(description="Convert encoded melody text to MIDI")
    parser.add_argument("input", nargs="?", type=Path, default=Path(__file__).resolve().parent / "outputs" / "myMelody-original.txt")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs" / "myMelody-decoded.mid")
    parser.add_argument("--decoded-text", type=Path, default=Path(__file__).resolve().parent / "outputs" / "myMelody-decoded.txt")
    args = parser.parse_args()
    decoded = decode_melody(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.decoded_text.parent.mkdir(parents=True, exist_ok=True)
    args.decoded_text.write_text(decoded + "\n", encoding="utf-8")
    write_midi(decoded, args.output)
    print(f"Wrote {sum(ch in NOTE_TOKENS for ch in decoded)} notes and {decoded.count('R')} rests to {args.output}")


if __name__ == "__main__":
    main()
