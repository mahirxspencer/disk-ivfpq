# Security policy

## Reporting a problem

Do not open a public issue for a security problem. Report it in private:
open the **Security** tab of this repository and click
**Report a vulnerability**. Only you and the maintainer can see the report
until an advisory is published.

Include the release or commit, the input file or command that triggers the
problem, and the effect (for example a crash, a hang, a read past the end of
a buffer, or a write outside an allocation).

## What is in scope

The engine reads index, vector, query and ground-truth files. The loaders
check magic, version, shape, offsets and file size before they read the
payload. The disk reader validates each cluster block on its first fill, on
both the `pread` and `mmap` backends, and assumes the index file does not
change while a reader holds it open. `docs/FORMAT.md` is the format contract.

A file that passes these checks and still causes one of these effects is in
scope, as is a malformed file that is accepted instead of rejected.

`scripts/fetch_vibe.sh` and `scripts/import_vibe.py` download and convert
public data sets; a problem in the upstream data or in `h5py` is out of scope
unless these scripts turn it into an engine fault.

## Supported versions

The latest release and `main` receive fixes. Older tags get no backports.
