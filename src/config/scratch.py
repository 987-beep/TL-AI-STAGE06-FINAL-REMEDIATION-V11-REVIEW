"""Root-confined temporary scratch workspace inside APPROVED_PROD_ROOT."""

from __future__ import annotations

import os
import tempfile

from src.config.runtime_paths import (
    APPROVED_PROD_ROOT,
    RuntimePathError,
    _check_no_reparse_escape,
    _is_within_root,
    verify_approved_installation_anchor,
)

APPROVED_SCRATCH_ROOT = os.path.join(APPROVED_PROD_ROOT, "_scratch")


def get_approved_scratch_dir(scratch_dir: str = APPROVED_SCRATCH_ROOT) -> str:
    """Validates and returns the root-confined scratch directory (rejects symlinks/junctions/escapes)."""
    verify_approved_installation_anchor()
    cand_abs = os.path.abspath(scratch_dir)
    if not _is_within_root(cand_abs, APPROVED_PROD_ROOT):
        raise RuntimePathError("Scratch directory must reside inside approved production root")
    os.makedirs(cand_abs, exist_ok=True)
    _check_no_reparse_escape(cand_abs, APPROVED_PROD_ROOT)
    cand_real = os.path.realpath(cand_abs)
    if not _is_within_root(cand_real, APPROVED_PROD_ROOT):
        raise RuntimePathError("Resolved scratch directory escapes approved production root")
    return cand_real


def create_scratch_file(suffix: str = ".tmp", prefix: str = "tl_") -> str:
    """Creates a unique temporary file strictly inside APPROVED_SCRATCH_ROOT."""
    sdir = get_approved_scratch_dir()
    fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=sdir)
    os.close(fd)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def scratch_temp_dir(prefix: str = "tl_dir_") -> tempfile.TemporaryDirectory[str]:
    """Creates a unique temporary directory strictly inside APPROVED_SCRATCH_ROOT."""
    sdir = get_approved_scratch_dir()
    return tempfile.TemporaryDirectory(prefix=prefix, dir=sdir, ignore_cleanup_errors=True)
