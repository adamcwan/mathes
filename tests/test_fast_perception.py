"""Small synthetic fixtures for existing parent-local and review regression tests."""
import pytest

from test_native_tasks import native
from test_perception_contract import scene


@pytest.fixture
def fast(native):
    _, tasks = native
    # Keep failure injection in this process. Child workers cannot see pytest mocks.
    tasks.config["perception"] = dict(execution="native_perception_fast_v1", geometry="none",
                                      review_worker_mode="in_process")
    return native


def final():
    return dict(reviewed_revision=1,
                self_check=dict(counts=True, relations=True, layout=True,
                                reason="Checked both object extents and the support relation in the reference and BEV."))
