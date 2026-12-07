import pytest

from supportiq.data.generate import generate_tickets


@pytest.fixture(scope="session")
def tmp_env(tmp_path_factory):
    """Isolated DB + artifacts dir so tests never touch real project data."""
    import importlib

    root = tmp_path_factory.mktemp("supportiq")
    import os

    os.environ["SUPPORTIQ_DB"] = str(root / "test.db")
    os.environ["SUPPORTIQ_ARTIFACTS"] = str(root / "artifacts")
    from supportiq import config

    importlib.reload(config)
    return root


@pytest.fixture(scope="session")
def tickets():
    return generate_tickets(n=600)
