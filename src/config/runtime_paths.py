"""Code-anchored approved installation-root boundary & runtime path configuration."""

from __future__ import annotations

import json
import os
import stat
from functools import lru_cache
from typing import Dict, List, Optional

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

# Explicit code-anchored approved installation roots (never derived from __file__ or JSON/env)
APPROVED_PROJECT_ROOT = os.path.realpath(r"A:\KAATYA TL BROS")
APPROVED_PROD_ROOT = os.path.realpath(r"A:\KAATYA TL BROS\TL AI SYSTEM\TL_AI_PRODUCTION")

# Backward-compatible aliases pointing strictly to the approved anchors
TRUSTED_PROD_ROOT = APPROVED_PROD_ROOT
IMMUTABLE_PROJECT_ROOT = APPROVED_PROJECT_ROOT
DEFAULT_CONFIG_PATH = os.path.join(APPROVED_PROD_ROOT, "config", "runtime_paths.json")


class RuntimePathError(RuntimeError):
    """Raised when a configured runtime path or installation location violates approved boundaries."""


def _is_within_root(target: str, root: str) -> bool:
    try:
        common = os.path.commonpath([os.path.normcase(target), os.path.normcase(root)])
        return common == os.path.normcase(root)
    except ValueError:
        return False


def _is_reparse_or_symlink(path: str) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def _check_no_reparse_escape(candidate: str, boundary: str) -> None:
    """Walks existing path components from boundary down to candidate and rejects symlinks/junctions."""
    norm_cand = os.path.abspath(candidate)
    cur = os.path.abspath(boundary)
    rel = os.path.relpath(norm_cand, cur)
    if rel == "." or rel.startswith("..") or os.path.splitdrive(rel)[0]:
        raise RuntimePathError("Path escapes approved workspace boundary")
    for part in rel.split(os.sep):
        if not part or part == ".":
            continue
        cur = os.path.join(cur, part)
        if os.path.lexists(cur) and _is_reparse_or_symlink(cur):
            raise RuntimePathError("Symlink, junction, or reparse-point escape rejected")


def verify_approved_installation_anchor(module_file: str = __file__) -> None:
    """Verifies the executing code resides inside APPROVED_PROD_ROOT (fail-closed if relocated)."""
    mod_abs = os.path.abspath(module_file)
    mod_real = os.path.realpath(mod_abs)
    if not _is_within_root(mod_real, APPROVED_PROD_ROOT):
        raise RuntimePathError("Source tree relocated outside approved installation root")
    if not _is_within_root(APPROVED_PROD_ROOT, APPROVED_PROJECT_ROOT):
        raise RuntimePathError("Approved production root outside approved project root")
    _check_no_reparse_escape(mod_abs, APPROVED_PROD_ROOT)


class RuntimePathsConfig:
    """Loads, confines, and validates runtime paths strictly inside APPROVED_PROJECT_ROOT."""

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        prod_root: str = APPROVED_PROD_ROOT,
        _module_file_for_anchor_check: str = __file__,
    ) -> None:
        verify_approved_installation_anchor(_module_file_for_anchor_check)

        if not isinstance(config_path, str) or not config_path.strip():
            raise RuntimePathError("Runtime config path must be a non-empty string")
        if config_path.startswith("\\\\") or config_path.startswith("//"):
            raise RuntimePathError("UNC/network runtime config paths are forbidden")
        if not isinstance(prod_root, str) or not prod_root.strip():
            raise RuntimePathError("Production root must be a non-empty string")

        resolved_prod = os.path.realpath(prod_root)
        if os.path.normcase(resolved_prod) != os.path.normcase(APPROVED_PROD_ROOT):
            raise RuntimePathError("Production root does not match approved installation root")

        self.project_root = APPROVED_PROJECT_ROOT
        self.prod_root = APPROVED_PROD_ROOT

        # Config file itself must reside inside APPROVED_PROD_ROOT without symlink/junction escape
        cfg_abs = config_path if os.path.isabs(config_path) else os.path.join(self.prod_root, config_path)
        cfg_real = os.path.realpath(cfg_abs)
        if not _is_within_root(cfg_real, self.prod_root):
            raise RuntimePathError("Runtime config file must reside inside the approved production workspace")
        _check_no_reparse_escape(cfg_abs, self.prod_root)
        if not os.path.isfile(cfg_real):
            raise RuntimePathError("Runtime paths configuration file not found")
        self.config_path = cfg_real

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as exc:
            raise RuntimePathError(f"Malformed runtime paths JSON: {exc.msg}") from exc

        if not isinstance(raw, dict) or not isinstance(raw.get("paths"), dict):
            raise RuntimePathError("Invalid runtime paths configuration structure")

        # Never allow config JSON to override or widen project_root
        if "project_root" in raw or "project_root_relative_to_prod" in raw:
            raise RuntimePathError("Config-driven project_root override is forbidden")

        self.directory_keys = set(str(k) for k in raw.get("directories", []))
        self._resolved: Dict[str, str] = {}

        for key, val in raw["paths"].items():
            if not isinstance(val, str) or not val.strip():
                raise RuntimePathError(f"Runtime path '{key}' must be a non-empty string")
            clean_val = val.strip()
            if clean_val.startswith("\\\\") or clean_val.startswith("//"):
                raise RuntimePathError(f"UNC/network path forbidden for runtime key '{key}'")
            if os.path.isabs(clean_val) or os.path.splitdrive(clean_val)[0] != "":
                raise RuntimePathError(f"Absolute or drive-substituted path forbidden for runtime key '{key}'")

            candidate = os.path.abspath(os.path.join(self.prod_root, clean_val))
            if not _is_within_root(candidate, self.project_root):
                raise RuntimePathError(f"Runtime path '{key}' traverses outside approved project root")
            _check_no_reparse_escape(candidate, self.project_root)

            resolved = os.path.realpath(candidate)
            if not _is_within_root(resolved, self.project_root):
                raise RuntimePathError(f"Resolved runtime path '{key}' escapes approved project root")
            self._resolved[str(key)] = resolved

    def get(self, key: str) -> str:
        if key not in self._resolved:
            raise RuntimePathError(f"Unknown runtime path key '{key}'")
        return self._resolved[key]

    def require_file(self, key: str) -> str:
        p = self.get(key)
        if os.path.isdir(p):
            raise RuntimePathError(f"Configured file resource '{key}' is a directory")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Configured runtime file '{key}' missing")
        return p

    def require_dir(self, key: str) -> str:
        p = self.get(key)
        if os.path.isfile(p):
            raise RuntimePathError(f"Configured directory resource '{key}' is a file")
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Configured runtime directory '{key}' missing")
        return p

    def require_resource(self, key: str) -> str:
        if key in self.directory_keys:
            return self.require_dir(key)
        return self.require_file(key)

    def validate_all(self) -> Dict[str, bool]:
        status: Dict[str, bool] = {}
        for key in self._resolved:
            p = self._resolved[key]
            status[key] = os.path.isdir(p) if key in self.directory_keys else os.path.isfile(p)
        return status

    def missing_resources(self) -> List[str]:
        return [k for k, ok in self.validate_all().items() if not ok]


@lru_cache(maxsize=4)
def get_runtime_paths(config_path: Optional[str] = None) -> RuntimePathsConfig:
    env_override = os.environ.get("TL_AI_RUNTIME_PATHS_JSON")
    cfg_path = config_path or env_override or DEFAULT_CONFIG_PATH
    return RuntimePathsConfig(config_path=cfg_path)
