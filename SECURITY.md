# Security policy

## Supported versions

Only the latest released version of fraudkernel gets security fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting
("Report a vulnerability" under the Security tab of this repository). If that is not available to you, email
the maintainer, Amir Shachar, at the address on his GitHub profile.

What to include: the version, a minimal way to reproduce the problem, and what you think the impact is.

What to expect: an acknowledgement within 5 working days and a fix or a written assessment within 30 days.
Reporters are credited in the changelog unless they prefer not to be.

## Scope

In scope: the `fraudkernel` package and its command line (`simulate`, `audit`, `recipes`), the workflows in
`.github/`, and anything that could leak a secret or execute untrusted input.

Specific areas worth a look:

- `fraudkernel audit` reads files you give it (Parquet or CSV) and writes a local HTML report. Report any way a crafted
  input file can run code, write outside the output path, or inject script into the report.
- The optional `llm` extra talks to a model provider. API keys are read from the environment and must never be
  written to a cassette, cache file or report. Report any path where one is.

Out of scope: findings that need a modified local install, and the realism of the synthetic data (open a normal
issue for that).

fraudkernel handles only synthetic or open-licensed data. Do not attach real customer data to a report.
