# Security policy

## Reporting a problem

Do not open a public issue for a security problem. Report it in private:
open the **Security** tab of this repository and click
**Report a vulnerability**. The report is visible only to you and the
maintainer until an advisory is published.

A useful report has the release or commit, the file or command that
triggers the problem, and the effect you saw (a crash, a hang, a read past
the end of a buffer, a write outside an allocation).

## What is in scope

The engine reads index, vector, query and ground-truth files. The loaders
check magic, version, shape, offsets and file size in bounded reads, and the
`pread` cache re-validates every block it fills; `docs/FORMAT.md` is the
format contract. A file that passes these checks and still causes a crash,
an out-of-bounds read or a write outside an allocation is in scope, and so
is a malformed file that is accepted instead of rejected.

`scripts/fetch_vibe.sh` and `scripts/import_vibe.py` download and convert
public data sets. A problem in the upstream data, or in `h5py` or `numpy`,
is out of scope here unless this repository's scripts turn it into a fault.

## Supported versions

The latest release and `main` receive fixes. Older tags get no backports.
