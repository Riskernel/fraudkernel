# FAQ

## Is the data real?

No. Everything `fraudkernel.make` returns is simulated, with a seed. The case notebooks rebuild publicly reported patterns, and
say which facts come from which source. Amounts and rates in the simulated worlds are cited or labelled illustrative in the
[design notes](design.md).

## Why not use `creditcard.csv`?

It is a useful teaching file, and fraudkernel does not replace it. A random split of it hides that real labels arrive late, are
noisy and are biased by the old queue. See [Concepts](concepts.md). fraudkernel can also read public datasets under open
licences; it never redistributes them.

## Does a good score here mean my model will work?

No. Scores on simulated data make traps visible. They do not predict performance on your data. For your own data, use
`fraudkernel audit`, which runs on your machine.

## Does `fraudkernel audit` send my data anywhere?

No. It reads a file you give it and writes a local HTML report.

## Do I need an API key?

No. Nothing in fraudkernel calls a model or needs a key. Every notebook runs offline.

## Can I use this to build a better fraud scheme?

fraudkernel frames adversarial content as "evade a detector on synthetic data". It does not contain guidance for real fraud and
contributions that do are not accepted.

## What licence is it under?

Code is Apache-2.0. Docs and the prose in notebooks are CC BY 4.0.

## How do I cite it?

Use `CITATION.cff` in the repository root.

## Who makes it?

Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel). See [Contributing](contributing.md) to help.
