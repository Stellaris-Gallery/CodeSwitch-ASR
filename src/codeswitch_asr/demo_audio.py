"""Safety checks for the presentation demo's audio (scripts/export_demo_data.py and
scripts/build_demo_html.py).

Two guarantees:

1. Privacy. Only audio inside ONE approved demo folder (default: recordings/demo/) is used,
   and never anything under the private participant folder (recordings/ours/).
   Every path (relative or absolute) is resolved first, following symlinks and "..".
   Two different kinds of check are used on purpose:
   - Approved-folder containment is FILESYSTEM-AWARE: a file is inside the approved folder
     only if one of its real parent directories IS that folder on disk (os.path.samefile,
     i.e. same device and inode). This is right on case-insensitive volumes (most macOS and
     Windows disks, where demo/ and DEMO/ are one folder) and on case-sensitive ones (Linux,
     case-sensitive APFS, where they are two different folders), without guessing which.
   - Private-folder detection is CONSERVATIVE: a path is private if it is (or is inside)
     a private folder on disk, OR if its folder names match recordings/ours ignoring case.
     Over-refusing here is the safe failure.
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


# ---- filesystem-aware containment (approved folder) ------------------------------------

def _same_dir(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:                       # missing / unreadable: not the same folder
        return False


def containing_ancestor(path: Path, folder: Path) -> Path | None:
    """The ancestor of `path` that is the SAME directory on disk as `folder`, or None.

    `path` should be resolved. Compares real directories (device + inode), so the answer
    follows the filesystem's own case rules instead of string comparison.
    """
    for ancestor in (path, *path.parents):
        if _same_dir(ancestor, folder):
            return ancestor
    return None


def is_inside(path: Path, folder: Path) -> bool:
    """True if `path` is `folder` or lies inside it, on this filesystem."""
    return containing_ancestor(Path(path), Path(folder)) is not None


# ---- conservative private-folder detection ----------------------------------------------

def _folded_parts(path: Path) -> tuple[str, ...]:
    return tuple(os.path.normcase(part).casefold() for part in path.parts)


def looks_within(path: Path, folder: Path) -> bool:
    """Case-INSENSITIVE string containment. Only used to detect private folders, where
    treating Recordings/Ours like recordings/ours is the safe (over-refusing) choice."""
    p, f = _folded_parts(Path(path)), _folded_parts(Path(folder))
    return len(p) >= len(f) and p[: len(f)] == f


def _has_private_parts(path: Path) -> bool:
    parts = _folded_parts(path)
    n = len(PRIVATE_PART_SEQUENCE)
    return any(parts[i : i + n] == PRIVATE_PART_SEQUENCE for i in range(len(parts) - n + 1))


def _resolved_private_dirs(private_dirs) -> list[Path]:
    return [Path(d).expanduser().resolve() for d in private_dirs]


def is_private(path: Path, private_dirs=PRIVATE_DIRS) -> bool:
    """Conservative: private on disk, private by (case-insensitive) name, or by name pattern."""
    path = Path(path)
    if _has_private_parts(path):
        return True
    return any(is_inside(path, p) or looks_within(path, p) for p in _resolved_private_dirs(private_dirs))


# ---- public checks ---------------------------------------------------------------------

def approved_demo_dir(demo_dir: str | Path, private_dirs=PRIVATE_DIRS) -> Path:
    """Resolve the approved demo folder and make sure it cannot reach private audio.

    The folder must exist, and must neither lie inside a private folder nor contain one
    (so recordings/ itself is not accepted, since it contains recordings/ours/). The overlap
    test is conservative: on disk, or by case-insensitive name.
    """
    folder = Path(demo_dir).expanduser()
    if not folder.is_dir():
        raise DemoAudioError(f"demo audio folder not found: {folder}")
    folder = folder.resolve(strict=True)
    if is_private(folder, private_dirs):
        raise DemoAudioError(f"demo audio folder {folder} is a private recordings folder")
    for private in _resolved_private_dirs(private_dirs):
        if is_inside(private, folder) or looks_within(private, folder):
            raise DemoAudioError(f"demo audio folder {folder} overlaps the private folder {private}")
    return folder


def resolve_demo_audio(path: str | Path, demo_dir: str | Path, private_dirs=PRIVATE_DIRS) -> Path:
    """Return the real path of `path` if it is an allowed demo audio file; raise otherwise.

    `path` may be relative (to the current directory) or absolute. It is resolved with
    symlinks followed; it must then be a regular file that is not private (conservative
    check) and that lies inside the approved demo folder ON DISK (filesystem-aware check).
    """
    folder = approved_demo_dir(demo_dir, private_dirs)
    candidate = Path(path).expanduser()
    try:
        real = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise DemoAudioError(f"audio not found: {candidate}") from None
    if not real.is_file():
        raise DemoAudioError(f"not a regular file: {candidate}")
    if is_private(real, private_dirs):
        raise DemoAudioError(
            f"refusing {candidate}: it resolves to {real}, which is private participant audio; "
            "record new demo sentences instead")
    if not is_inside(real, folder):
        raise DemoAudioError(
            f"refusing {candidate}: it resolves to {real}, outside the approved demo folder {folder}")
    return real


def relative_to_folder(real: Path, folder: Path) -> str:
    """POSIX path of `real` below `folder`, where `folder` is matched on disk."""
    ancestor = containing_ancestor(Path(real), Path(folder))
    if ancestor is None:
        raise DemoAudioError(f"{real} is not inside {folder}")
    return Path(*Path(real).parts[len(ancestor.parts):]).as_posix()


def portable_path(path: str | Path, root: Path = REPO_ROOT) -> str:
    """A path that is safe to publish: repository-relative when inside the repository
    (checked on disk), otherwise only its last two components, marked external."""
    real = Path(path).expanduser().resolve()
    ancestor = containing_ancestor(real, root)
    if ancestor is not None:
        rel = Path(*real.parts[len(ancestor.parts):]).as_posix()
        return rel or "."
    tail = Path(*real.parts[-2:]).as_posix() if len(real.parts) >= 2 else real.name
    return f"external:{tail}"


# ---- integrity -------------------------------------------------------------------------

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
