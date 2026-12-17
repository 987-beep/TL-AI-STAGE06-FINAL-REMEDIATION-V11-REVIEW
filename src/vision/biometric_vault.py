"""Encrypted Biometric Vault (DPAPI DEK + AES-256-GCM + Crash-Safe Key Rotation + SQLite secure_delete)."""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import struct
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.config.runtime_paths import get_runtime_paths
from src.interface.auth import dpapi_protect, dpapi_unprotect

VALID_MODALITIES = ("face", "speaker")

_AESGCM_WORKER = r"""
import base64, json, sys
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

req = json.loads(sys.stdin.read())
key = base64.b64decode(req["key"])
nonce = base64.b64decode(req["nonce"])
data = base64.b64decode(req["data"])
aad = base64.b64decode(req["aad"])
if req["op"] == "enc":
    out = AESGCM(key).encrypt(nonce, data, aad)
elif req["op"] == "dec":
    out = AESGCM(key).decrypt(nonce, data, aad)
else:
    raise ValueError(f"Unknown op: {req['op']}")
print(base64.b64encode(out).decode("ascii"))
"""


def _run_aesgcm(op: str, key: bytes, nonce: bytes, data: bytes, aad: bytes, crypto_python: Optional[str] = None) -> bytes:
    py = crypto_python or get_runtime_paths().get("crypto_python")
    if not os.path.isfile(py):
        raise FileNotFoundError(f"Configured crypto_python missing: {py}")
    payload = json.dumps({
        "op": op,
        "key": base64.b64encode(key).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "data": base64.b64encode(data).decode("ascii"),
        "aad": base64.b64encode(aad).decode("ascii"),
    })
    proc = subprocess.run(
        [py, "-c", _AESGCM_WORKER],
        input=payload,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"AESGCM worker failed: {proc.stderr.strip()}")
    return base64.b64decode(proc.stdout.strip().splitlines()[-1])


class BiometricVault:
    """Stores consent-based face & speaker embeddings with crash-safe key rotation; never logs raw vectors."""

    def __init__(self, db_path: str, dek_path: Optional[str] = None, crypto_python: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self.db_path = db_path
        self.dek_path = dek_path
        self.crypto_python = crypto_python or get_runtime_paths().get("crypto_python")
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA secure_delete = ON")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")

        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_meta (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bio_templates_v2 (
                    user_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    key_ver INTEGER NOT NULL,
                    nonce BLOB NOT NULL,
                    ct BLOB NOT NULL,
                    consent_ts REAL NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, modality)
                )
                """
            )

        row = self._conn.execute("SELECT v FROM vault_meta WHERE k = 'key_ver'").fetchone()
        self._key_ver = int(row[0]) if row else 1
        if not row:
            with self._conn:
                self._conn.execute("INSERT OR IGNORE INTO vault_meta (k, v) VALUES ('key_ver', ?)", (str(self._key_ver),))

        if dek_path is not None:
            self._dek = self._load_or_recover_dek(dek_path)
        else:
            self._dek = os.urandom(32)
            self._ensure_key_check(self._dek, self._key_ver)

    def _make_key_check_json(self, dek: bytes, key_ver: int) -> str:
        nonce = os.urandom(12)
        aad = f"vault|key_check|v{key_ver}".encode("utf-8")
        ct = _run_aesgcm("enc", dek, nonce, b"TL_AI_VAULT_OK", aad, self.crypto_python)
        return json.dumps({
            "v": key_ver,
            "n": base64.b64encode(nonce).decode("ascii"),
            "c": base64.b64encode(ct).decode("ascii"),
        })

    def _verify_key_check(self, dek: bytes, key_ver: int, marker_json: str) -> bool:
        try:
            d = json.loads(marker_json)
            if int(d["v"]) != key_ver:
                return False
            nonce = base64.b64decode(d["n"])
            ct = base64.b64decode(d["c"])
            aad = f"vault|key_check|v{key_ver}".encode("utf-8")
            plain = _run_aesgcm("dec", dek, nonce, ct, aad, self.crypto_python)
            return plain == b"TL_AI_VAULT_OK"
        except Exception:
            return False

    def _ensure_key_check(self, dek: bytes, key_ver: int) -> None:
        row = self._conn.execute("SELECT v FROM vault_meta WHERE k = 'key_check'").fetchone()
        if not row:
            marker = self._make_key_check_json(dek, key_ver)
            with self._conn:
                self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('key_check', ?)", (marker,))

    @staticmethod
    def _write_dpapi_file(path: str, dek: bytes) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(dpapi_protect(dek))
            f.flush()
            os.fsync(f.fileno())

    def _load_or_recover_dek(self, dek_path: str) -> bytes:
        staging_path = f"{dek_path}.staging"
        prev_path = f"{dek_path}.prev"
        row = self._conn.execute("SELECT v FROM vault_meta WHERE k = 'key_check'").fetchone()

        # Fresh vault initialization
        if not os.path.exists(dek_path) and not os.path.exists(staging_path):
            if row is not None:
                raise RuntimeError("BiometricVault key file missing while vault metadata exists; failing closed")
            dek = os.urandom(32)
            self._write_dpapi_file(dek_path, dek)
            self._ensure_key_check(dek, self._key_ver)
            return dek

        # If no key_check yet (legacy), initialize it from dek_path
        if row is None:
            with open(dek_path, "rb") as f:
                dek = dpapi_unprotect(f.read())
            self._ensure_key_check(dek, self._key_ver)
            return dek

        marker_json = row[0]

        # 1. Try primary DEK file
        if os.path.exists(dek_path):
            try:
                with open(dek_path, "rb") as f:
                    cand = dpapi_unprotect(f.read())
                if self._verify_key_check(cand, self._key_ver, marker_json):
                    # Clean up any abandoned staging/prev files from pre-commit crash
                    for p in (staging_path, prev_path):
                        if os.path.exists(p):
                            os.remove(p)
                    with self._conn:
                        self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('rotation_state', 'idle')")
                    return cand
            except Exception:
                pass

        # 2. Try staged DEK (crash after DB commit, before promoting staging -> primary)
        if os.path.exists(staging_path):
            try:
                with open(staging_path, "rb") as f:
                    cand_stg = dpapi_unprotect(f.read())
                if self._verify_key_check(cand_stg, self._key_ver, marker_json):
                    os.replace(staging_path, dek_path)
                    if os.path.exists(prev_path):
                        os.remove(prev_path)
                    with self._conn:
                        self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('rotation_state', 'idle')")
                    return cand_stg
            except Exception:
                pass

        # 3. Try previous DEK backup
        if os.path.exists(prev_path):
            try:
                with open(prev_path, "rb") as f:
                    cand_prev = dpapi_unprotect(f.read())
                if self._verify_key_check(cand_prev, self._key_ver, marker_json):
                    os.replace(prev_path, dek_path)
                    if os.path.exists(staging_path):
                        os.remove(staging_path)
                    with self._conn:
                        self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('rotation_state', 'idle')")
                    return cand_prev
            except Exception:
                pass

        raise RuntimeError("BiometricVault key/database mismatch or tampering detected; failing closed")

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("BiometricVault is closed")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    @staticmethod
    def _validate_modality(modality: str) -> str:
        mod = (modality or "").strip().lower()
        if mod not in VALID_MODALITIES:
            raise ValueError(f"Invalid modality '{modality}'; expected one of {VALID_MODALITIES}")
        return mod

    @staticmethod
    def _check_ownership(user_id: str, actor_user_id: Optional[str], actor_is_admin: bool) -> None:
        if actor_user_id is not None and actor_user_id != user_id and not actor_is_admin:
            raise PermissionError(f"User '{actor_user_id}' cannot access or modify biometric profile for '{user_id}'")

    def enroll(
        self,
        user_id: str,
        embedding: Sequence[float],
        explicit_consent: bool,
        modality: str = "face",
        actor_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
    ) -> None:
        if not explicit_consent:
            raise PermissionError("Explicit user consent is required before biometric enrollment")
        if not user_id or not user_id.strip():
            raise ValueError("user_id required")
        mod = self._validate_modality(modality)
        self._check_ownership(user_id, actor_user_id, actor_is_admin)

        vec = [float(v) for v in embedding]
        if not vec:
            raise ValueError("Biometric embedding cannot be empty")
        raw = struct.pack(f"{len(vec)}f", *vec)
        nonce = os.urandom(12)
        with self._lock:
            self._ensure_open_locked()
            hook = getattr(self, "_lock_hook", None)
            if hook is not None:
                hook("enroll")
            kver = self._key_ver
            dek = self._dek
            aad = f"{user_id}|{mod}|v{kver}".encode("utf-8")
            ct = _run_aesgcm("enc", dek, nonce, raw, aad, self.crypto_python)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO bio_templates_v2 (user_id, modality, key_ver, nonce, ct, consent_ts, revoked)
                    VALUES (?, ?, ?, ?, ?, ?, 0)
                    ON CONFLICT(user_id, modality) DO UPDATE SET
                        key_ver=excluded.key_ver,
                        nonce=excluded.nonce,
                        ct=excluded.ct,
                        consent_ts=excluded.consent_ts,
                        revoked=0
                    """,
                    (user_id, mod, kver, nonce, ct, time.time()),
                )

    def list_enrolled_user_ids(self, modality: str = "face") -> List[str]:
        mod = self._validate_modality(modality)
        with self._lock:
            self._ensure_open_locked()
            rows = self._conn.execute(
                "SELECT user_id FROM bio_templates_v2 WHERE modality = ? AND revoked = 0",
                (mod,),
            ).fetchall()
            return [str(r[0]) for r in rows]

    def get_consent_record(
        self,
        user_id: str,
        modality: str = "face",
        actor_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
    ) -> Dict[str, Any]:
        mod = self._validate_modality(modality)
        self._check_ownership(user_id, actor_user_id, actor_is_admin)
        with self._lock:
            self._ensure_open_locked()
            row = self._conn.execute(
                "SELECT key_ver, consent_ts, revoked FROM bio_templates_v2 WHERE user_id = ? AND modality = ?",
                (user_id, mod),
            ).fetchone()
            if not row or int(row[2]) != 0:
                return {"user_id": user_id, "modality": mod, "enrolled": False}
            return {
                "user_id": user_id,
                "modality": mod,
                "enrolled": True,
                "key_ver": int(row[0]),
                "consent_ts": float(row[1]),
            }

    def get_all_active_templates(self, modality: str = "face") -> Dict[str, List[float]]:
        mod = self._validate_modality(modality)
        with self._lock:
            self._ensure_open_locked()
            rows = self._conn.execute(
                "SELECT user_id, key_ver, nonce, ct FROM bio_templates_v2 WHERE modality = ? AND revoked = 0",
                (mod,),
            ).fetchall()
            out: Dict[str, List[float]] = {}
            for uid, kver, nonce, ct in rows:
                aad = f"{uid}|{mod}|v{kver}".encode("utf-8")
                plain = _run_aesgcm("dec", self._dek, bytes(nonce), bytes(ct), aad, self.crypto_python)
                if len(plain) % 4 != 0 or len(plain) == 0:
                    raise ValueError(f"Corrupt biometric payload length for {uid}/{mod}")
                count = len(plain) // 4
                out[str(uid)] = list(struct.unpack(f"{count}f", plain))
            return out

    def rotate_key(self, _test_fail_hook: Optional[Callable[[str], None]] = None) -> int:
        """Crash-safe 2-phase key rotation: stage new key -> atomic DB commit -> promote key."""
        with self._lock:
            self._ensure_open_locked()
            return self._rotate_key_locked(_test_fail_hook)

    def _rotate_key_locked(self, _test_fail_hook: Optional[Callable[[str], None]] = None) -> int:
        def _hook(phase: str) -> None:
            if _test_fail_hook is not None:
                _test_fail_hook(phase)

        _hook("before_staging")
        rows = self._conn.execute(
            "SELECT user_id, modality, key_ver, nonce, ct FROM bio_templates_v2 WHERE revoked = 0"
        ).fetchall()
        decrypted: List[tuple[str, str, bytes]] = []
        for uid, mod, kver, nonce, ct in rows:
            aad = f"{uid}|{mod}|v{kver}".encode("utf-8")
            plain = _run_aesgcm("dec", self._dek, bytes(nonce), bytes(ct), aad, self.crypto_python)
            decrypted.append((str(uid), str(mod), plain))

        new_ver = self._key_ver + 1
        new_dek = os.urandom(32)
        new_marker = self._make_key_check_json(new_dek, new_ver)

        if self.dek_path is not None:
            staging_path = f"{self.dek_path}.staging"
            prev_path = f"{self.dek_path}.prev"
            self._write_dpapi_file(prev_path, self._dek)
            _hook("during_staging")
            self._write_dpapi_file(staging_path, new_dek)

        reencrypted: List[tuple[int, bytes, bytes, str, str]] = []
        for idx, (uid, mod, plain) in enumerate(decrypted):
            if idx == 0:
                _hook("during_reencrypt")
            new_nonce = os.urandom(12)
            new_aad = f"{uid}|{mod}|v{new_ver}".encode("utf-8")
            new_ct = _run_aesgcm("enc", new_dek, new_nonce, plain, new_aad, self.crypto_python)
            reencrypted.append((new_ver, new_nonce, new_ct, uid, mod))

        _hook("before_db_commit")
        with self._conn:
            for new_ver_i, new_nonce, new_ct, uid, mod in reencrypted:
                self._conn.execute(
                    "UPDATE bio_templates_v2 SET key_ver = ?, nonce = ?, ct = ? WHERE user_id = ? AND modality = ?",
                    (new_ver_i, new_nonce, new_ct, uid, mod),
                )
            self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('key_ver', ?)", (str(new_ver),))
            self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('key_check', ?)", (new_marker,))
            self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('rotation_state', 'db_committed')")
        _hook("after_db_commit")

        if self.dek_path is not None:
            staging_path = f"{self.dek_path}.staging"
            prev_path = f"{self.dek_path}.prev"
            _hook("during_promote")
            os.replace(staging_path, self.dek_path)
            if os.path.exists(prev_path):
                os.remove(prev_path)
            with self._conn:
                self._conn.execute("INSERT OR REPLACE INTO vault_meta (k, v) VALUES ('rotation_state', 'idle')")

        self._dek = new_dek
        self._key_ver = new_ver
        return new_ver

    def revoke_and_delete(
        self,
        user_id: str,
        modality: Optional[str] = None,
        actor_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
    ) -> bool:
        self._check_ownership(user_id, actor_user_id, actor_is_admin)
        mod = self._validate_modality(modality) if modality is not None else None
        with self._lock:
            self._ensure_open_locked()
            with self._conn:
                if mod is not None:
                    cur = self._conn.execute(
                        "DELETE FROM bio_templates_v2 WHERE user_id = ? AND modality = ?",
                        (user_id, mod),
                    )
                else:
                    cur = self._conn.execute(
                        "DELETE FROM bio_templates_v2 WHERE user_id = ?",
                        (user_id,),
                    )
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return cur.rowcount > 0
