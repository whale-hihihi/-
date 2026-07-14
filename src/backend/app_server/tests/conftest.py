import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.security import create_access_token

_TEST_USER_ID = "sys-admin-00000000-0000-0000-0000-00"


@pytest.fixture
def admin_token():
    return create_access_token(subject=_TEST_USER_ID, role="admin")


@pytest.fixture
def auth_headers(admin_token):
    return {"Authorization": f"Bearer {admin_token}"}
