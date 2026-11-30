# Third-party notices

## Transformer architecture

The model in `melody_transformer/model.py`, the original scripts in `original/` and the
training loop in the notebooks are adapted from **Andrej Karpathy's** GPT lecture code
([karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture)), part of
*Neural Networks: Zero to Hero*. The course version was prepared by **Giovanni Di Liberto**
for CSU44061 Machine Learning at Trinity College Dublin.

> MIT License
>
> Copyright (c) Andrej Karpathy
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software
> and associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
> NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
> OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Melody corpus and MIDI conventions

`data/inputMelodiesAugmented.txt` was provided by the course. It derives from the
[BiMMuDa](https://github.com/madelinehamilton/BiMMuDa) MIDI dataset through teaching-staff
preprocessing; see BiMMuDa for its credits and licence. The note-to-MIDI conventions follow the
course utility attributed to Giovanni Di Liberto. The MIT licence of this repository doesn't
apply to the corpus or the course materials.
