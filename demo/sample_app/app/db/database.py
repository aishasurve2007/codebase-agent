"""A tiny in-memory user store standing in for a real database."""


class UserStore:
    def __init__(self):
        self._users = {}

    def add(self, email, password_hash):
        email = email.lower()
        if email in self._users:
            raise ValueError("email already registered")
        self._users[email] = {"email": email, "password_hash": password_hash}
        return self._users[email]

    def get(self, email):
        return self._users.get(email.lower())


db = UserStore()
