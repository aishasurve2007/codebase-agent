"""Password hashing and signed access tokens (stdlib only)."""
import base64
import hashlib
import hmac
import json
import os
import time

from app.core.config import SECRET_KEY, TOKEN_EXPIRE_SECONDS


def hash_password(password, salt=None):
    """Hash a password with PBKDF2-SHA256. Returns 'salt$hash' as hex."""
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000)
    return f"{salt}${digest.hex()}"


def verify_password(password, stored):
    """Check a password against a stored 'salt$hash' value."""
    try:
        salt, _ = stored.split("$", 1)
    except ValueError:
        return False
    return hmac.compare_digest(hash_password(password, salt), stored)


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_access_token(user_id, expires_in=TOKEN_EXPIRE_SECONDS, now=None):
    """Create a signed token: base64(payload).base64(HMAC-SHA256 signature)."""
    if not user_id:
        raise ValueError("user_id is required")
    issued = int(now if now is not None else time.time())
    payload = json.dumps({"sub": user_id, "exp": issued + expires_in}).encode()
    signature = hmac.new(SECRET_KEY.encode(), payload, hashlib.sha256).digest()
    return f"{_b64(payload)}.{_b64(signature)}"


def decode_access_token(token, now=None):
    """Verify a token's signature and expiry. Returns the user id or None."""
    try:
        payload_b64, sig_b64 = token.split(".")
        payload = _unb64(payload_b64)
        expected = hmac.new(SECRET_KEY.encode(), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _unb64(sig_b64)):
            return None
        data = json.loads(payload)
    except (ValueError, json.JSONDecodeError):
        return None
    current = now if now is not None else time.time()
    if data.get("exp", 0) < current:
        return None
    return data.get("sub")
