"""Auth endpoints: register and log in."""
from app.core.config import MIN_PASSWORD_LENGTH
from app.core.security import create_access_token, hash_password, verify_password
from app.db.database import db


def register(email, password, store=db):
    """Register a new user and return an access token."""
    if "@" not in email:
        raise ValueError("invalid email")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    user = store.add(email, hash_password(password))
    return create_access_token(user["email"])


def login(email, password, store=db):
    """Return an access token if the credentials are valid, else None."""
    user = store.get(email)
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return create_access_token(user["email"])
