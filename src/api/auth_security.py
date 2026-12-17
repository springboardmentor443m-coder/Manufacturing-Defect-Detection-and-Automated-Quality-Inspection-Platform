"""VisionInspect AI — Cryptographic Password, Token, Policy, and Rate-Limit Primitives."""

from __future__ import annotations

import collections
import functools
import hashlib
import hmac
import math
import re
import secrets
import threading
import time
from typing import Deque, Dict, List, Tuple

from argon2 import PasswordHasher, Type as Argon2Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

PASSWORD_MIN_LENGTH = 10
PASSWORD_MAX_LENGTH = 128

_EMAIL_RE = re.compile(
    r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)
_UPPER_RE = re.compile(r"[A-Z]")
_LOWER_RE = re.compile(r"[a-z]")
_DIGIT_RE = re.compile(r"[0-9]")
_SPECIAL_RE = re.compile(r"[^A-Za-z0-9\s]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# OWASP Argon2id profile: memory_cost=19 MiB, time_cost=2, parallelism=1
_PASSWORD_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=19456,
    parallelism=1,
    hash_len=32,
    salt_len=16,
    type=Argon2Type.ID,
)


@functools.lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """Process-local dummy Argon2id hash to equalize timing on unknown-email logins."""
    return _PASSWORD_HASHER.hash("VisionInspect!Dummy99")


def hash_password(password: str) -> str:
    """Hashes a plaintext password with Argon2id and a unique cryptographic salt."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verifies a candidate plaintext password against an Argon2id digest safely."""
    if not password or not password_hash:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password(password: str) -> None:
    """Consumes equivalent Argon2id verification time when an account does not exist."""
    verify_password(password or "fallback", _dummy_password_hash())


def needs_rehash(password_hash: str) -> bool:
    """Returns True if an existing digest should be upgraded to current Argon2id params."""
    try:
        return _PASSWORD_HASHER.check_needs_rehash(password_hash)
    except InvalidHashError:
        return False


def generate_session_token() -> str:
    """Generates a 256-bit cryptographically random session token."""
    return secrets.token_urlsafe(32)


def generate_csrf_token() -> str:
    """Generates a 192-bit cryptographically random CSRF token."""
    return secrets.token_urlsafe(24)


def sha256_hex(raw_value: str) -> str:
    """Computes SHA-256 hex digest for non-reversible DB storage of bearer/CSRF tokens."""
    return hashlib.sha256(raw_value.encode("utf-8")).hexdigest()


def constant_time_equals(left: str, right: str) -> bool:
    """Constant-time string comparison safe against timing side-channels."""
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def normalize_email(raw_email: str) -> str:
    return raw_email.strip().lower()


def validate_email_format(raw_email: str) -> str:
    normalized = normalize_email(raw_email)
    if not normalized or len(normalized) > 255 or not _EMAIL_RE.match(normalized):
        raise ValueError("Enter a valid email address (for example, name@company.com).")
    return normalized


def validate_password_policy(password: str) -> List[str]:
    """Evaluates password compliance without echoing raw secret characters."""
    violations: List[str] = []
    if len(password) < PASSWORD_MIN_LENGTH or len(password) > PASSWORD_MAX_LENGTH:
        violations.append(
            f"Password must be between {PASSWORD_MIN_LENGTH} and {PASSWORD_MAX_LENGTH} characters."
        )
    if _CONTROL_RE.search(password):
        violations.append("Password must not contain control characters.")
    if not _UPPER_RE.search(password):
        violations.append("Password must include at least one uppercase letter (A-Z).")
    if not _LOWER_RE.search(password):
        violations.append("Password must include at least one lowercase letter (a-z).")
    if not _DIGIT_RE.search(password):
        violations.append("Password must include at least one digit (0-9).")
    if not _SPECIAL_RE.search(password):
        violations.append("Password must include at least one special character.")
    return violations


class AuthRateLimiter:
    """Thread-safe sliding-window rate limiter for authentication endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def check_and_consume(
        self,
        key: str,
        *,
        max_attempts: int,
        window_sec: int,
    ) -> Tuple[bool, int]:
        """Checks rate limit bucket and records attempt when allowed.

        Returns `(allowed, retry_after_seconds)`.
        """
        now = time.monotonic()
        cutoff = now - float(window_sec)
        with self._lock:
            bucket = self._buckets.setdefault(key, collections.deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_attempts:
                retry_after = max(1, int(math.ceil(float(window_sec) - (now - bucket[0]))))
                return False, retry_after
            bucket.append(now)
            return True, 0
