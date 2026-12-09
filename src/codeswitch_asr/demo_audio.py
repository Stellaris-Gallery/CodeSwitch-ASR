"""Safety checks for the presentation demo's audio (scripts/export_demo_data.py and
scripts/build_demo_html.py).

Two guarantees:

1. Privacy. Only audio inside ONE approved demo folder (default: recordings/demo/) is used,
   and never anything under the private participant folder (recordings/ours/). Every path is
   resolved first (relative or absolute, symlinks, "..") and folders are compared
   case-insensitively, because macOS and Windows file systems usually ignore case
   (recordings/ours and Recordings/Ours are the same folder there).
2. Integrity. The audio embedded in the demo page is byte-for-byte the audio the models were
   run on: the export records a SHA-256 digest, and the page builder recomputes it from the
   exact bytes it embeds. A missing or different digest stops the build (fail closed).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEMO_DIR = REPO_ROOT / "recordings" / "demo"
PRIVATE_DIRS: tuple[Path, ...] = (REPO_ROOT / "recordings" / "ours",)
# Folder-name pattern that is private wherever it appears (e.g. in another clone of the repo).
PRIVATE_PART_SEQUENCE = ("recordings", "ours")


class DemoAudioError(ValueError):
    """Raised when a demo audio file is not allowed or does not match its recorded digest."""


def _key(path: Path) -> tuple[str, ...]:
    """Path parts for comparison: OS-normalized and case-folded."""
    return tuple(os.path.normcase(part).casefold() for part in path.parts)


def is_within(path: Path, folder: Path) -> bool:
    """True if `path` is `folder` or lies inside it (case-insensitive).

    Both paths must already be resolved; this only compares their parts, so
    /x/Recordings/Ours/a.wav is inside /x/recordings/ours.
    """
    p, f = _key(Path(path)), _key(Path(folder))
    return len(p) >= len(f) and p[: len(f)] == f


def _has_private_parts(path: Path) -> bool:
    parts = _key(path)
    n = len(PRIVATE_PART_SEQUENCE)
    return any(parts[i : i + n] == PRIVATE_PART_SEQUENCE for i in range(len(parts) - n + 1))


def _resolved_private_dirs(private_dirs) -> list[Path]:
    return [Path(d).expanduser().resolve() for d in private_dirs]


def approved_demo_dir(demo_dir: str | Path, private_dirs=PRIVATE_DIRS) -> Path:
    """Resolve the approved demo folder and make sure it cannot reach private audio.

    The folder must exist, and must neither lie inside a private folder nor contain one
    (so recordings/ itself is not accepted, since it contains recordings/ours/).
    """
    folder = Path(demo_dir).expanduser()
    if not folder.is_dir():
        raise DemoAudioError(f"demo audio folder not found: {folder}")
    folder = folder.resolve(strict=True)
    if _has_private_parts(folder):
        raise DemoAudioError(f"demo audio folder {folder} is a private recordings folder")
    for private in _resolved_private_dirs(private_dirs):
        if is_within(folder, private) or is_within(private, folder):
            raise DemoAudioError(f"demo audio folder {folder} overlaps the private folder {private}")
    return folder


def resolve_demo_audio(path: str | Path, demo_dir: str | Path, private_dirs=PRIVATE_DIRS) -> Path:
    """Return the real path of `path` if it is an allowed demo audio file; raise otherwise.

    `path` may be relative (to the current directory) or absolute. It is resolved with
    symlinks followed, then it must be a regular file inside the approved demo folder and
    outside every private folder.
    """
    folder = approved_demo_dir(demo_dir, private_dirs)
    candidate = Path(path).expanduser()
    try:
        real = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise DemoAudioError(f"audio not found: {candidate}") from None
    if not real.is_file():
        raise DemoAudioError(f"not a regular file: {candidate}")
    if _has_private_parts(real) or any(is_within(real, p) for p in _resolved_private_dirs(private_dirs)):
        raise DemoAudioError(
            f"refusing {candidate}: it resolves to {real}, which is private participant audio; "
            "record new demo sentences instead")
    if not is_within(real, folder):
        raise DemoAudioError(
            f"refusing {candidate}: it resolves to {real}, outside the approved demo folder {folder}")
    return real


def relative_to_folder(real: Path, folder: Path) -> str:
    """POSIX path of `real` below `folder` (both resolved; case-insensitive containment)."""
    if not is_within(real, folder):
        raise DemoAudioError(f"{real} is not inside {folder}")
    return Path(*real.parts[len(folder.parts):]).as_posix()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_verified(path: str | Path, expected_sha256: str | None) -> bytes:
    """Read the file once and check those exact bytes against the export-time digest."""
    if not expected_sha256:
        raise DemoAudioError(
            f"no recorded SHA-256 for {path}; re-run scripts/export_demo_data.py")
    data = Path(path).read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha256.lower():
        raise DemoAudioError(
            f"{path} changed since export (SHA-256 {actual[:12]}... != recorded "
            f"{expected_sha256[:12]}...); its transcripts and CTC frames would not match. "
            "Re-run the export on this audio.")
    return data
