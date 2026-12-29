import unittest
from datetime import timedelta

import jwt

from app.auth import create_access_token
from app.config import ALGORITHM, SECRET_KEY


class AccessTokenTests(unittest.TestCase):
    def test_access_token_is_signed_and_contains_subject(self):
        token = create_access_token({"sub": "qa@example.com"})

        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])

        self.assertEqual(payload["sub"], "qa@example.com")
        self.assertIn("exp", payload)

    def test_zero_expiry_is_not_replaced_by_default_lifetime(self):
        token = create_access_token(
            {"sub": "qa@example.com"}, expires_delta=timedelta(0)
        )

        with self.assertRaises(jwt.ExpiredSignatureError):
            jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


if __name__ == "__main__":
    unittest.main()
