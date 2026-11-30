# Melody corpus

`inputMelodiesAugmented.txt` is the training file provided by the course. It derives from the
[BiMMuDa](https://github.com/madelinehamilton/BiMMuDa) MIDI dataset through teaching-staff
preprocessing that reduces each melody to one octave and writes it out in several keys.

Each line is one melody. Each character is one step: a pitch class (`C c D d E F f G g A a B`,
lower case for sharps) or `R` for a rest.

| | |
|---|---:|
| Melodies (lines) | 1,825 |
| Distinct tunes | 365 |
| Keys per tune | 5 |
| Characters | 710,155 |

The file is unchanged. The underlying MIDI collection isn't included; see BiMMuDa for its
credits and licence.
