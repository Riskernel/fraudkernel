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

In scope: the `fraudkernel` package and its command line (`simulate`, `audit`), the workflows in
`.github/`, and anything that could leak a secret or execute untrusted input.

Specific areas worth a look:

- `fraudkernel audit` reads files you give it (Parquet or CSV) and writes a local HTML report. Report any way a crafted
  input file can run code, write outside the output path, or inject script into the report.

Out of scope: findings that need a modified local install, and the realism of the synthetic data (open a normal
issue for that).

fraudkernel handles only synthetic or open-licensed data. Do not attach real customer data to a report.

## How the project protects itself

- Every push and pull request runs a secret scan (gitleaks) and CodeQL code scanning (Python and the workflow files).
- A weekly OpenSSF Scorecard run grades the supply chain, and `pip-audit` checks the installed dependencies against public
  vulnerability databases on every push and once a week.
- Every GitHub Action is pinned to a full commit hash, and Dependabot proposes the updates, so a moved tag cannot change
  what runs.
- Workflows get read-only permissions by default; the few that need more (code scanning, scorecard, trusted publishing)
  declare it per job.
- Models are never stored as pickle files, and a test fails on any pickle use.
- Every contribution is signed off under the Developer Certificate of Origin.
