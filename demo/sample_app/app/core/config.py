"""Application settings, loaded from environment variables."""
import os

SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
TOKEN_EXPIRE_SECONDS = int(os.getenv("TOKEN_EXPIRE_SECONDS", "3600"))
MIN_PASSWORD_LENGTH = 8
