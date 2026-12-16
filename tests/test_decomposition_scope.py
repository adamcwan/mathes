import numpy as np

from native3d.fixed_geometry import inspect_components
from native3d.measured_candidates import refresh_measured


def test_published_parts_are_one_support_for_additions():
    def mesh(name, x, side=1):
        return name, np.array([[x, 0, 0], [x+side, 0, 0], [x, side, side]]), [[0, 1, 2]]

    parts = [mesh("host", 0), mesh("piece", 3), mesh("added", 3.01), mesh("far", 10, 3)]
    result = inspect_components(parts, assembly_members={"host", "piece"})
    assert [r["members"] for r in result["detached_groups"]] == [["far"]]
    assert result["core"] in ("host", "piece")
    assert inspect_components(parts[:2])["state"] == "separated"


def test_mixed_history_never_reactivates_internal_gaps():
    def old(member):
        return dict(issue_id=member, objects=["x"], structure_check={
            "part_a": "host", "detached_count": 1,
            "detached_groups": [{"members": [member], "member_count": 1}]})
    check = {"state": "separated", "exempt_members": ["host", "piece"]}
    kept, audit = refresh_measured([old("piece"), old("added")], {"x": check}, [])
    assert [r["issue_id"] for r in kept] == ["added"]
    assert audit[0]["state"] == "assembly_parts_exempt"
