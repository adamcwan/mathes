"""An unowned visual observation is reviewable without inventing an instance."""
import pytest

from native3d import hierarchical_issues as h
from native3d.parallel_verifier import _partition_global_candidates
from native3d.quality_candidates import Candidates


@pytest.mark.parametrize("subtype", ["structure", "support", "collision"])
def test_unassigned_evidence_reaches_review(subtype):
    ids = ["u", "v"]
    api = Candidates(ids, [], autonomous=True)
    evidence = "A visible break interrupts the shared assembly."
    observation = [-1, list(h.CATALOG).index(subtype), "common span", 1, evidence, 71, 1, 0]
    rows = api.visual_rows({"f": [observation]}, "visual_plausibility", ids)
    row, = rows
    assert row["objects"] == [] and row["category"] == "global"
    assert row["evidence_ids"] == ["visual_current"]
    assert h.candidate_key(row) != h.candidate_key(dict(row, repair_owner_source="unresolved_pair_no_owner_invented"))
    pool, _, _ = api.candidate_pool({"visual_plausibility": rows}, 3, 6)
    priority, standard = _partition_global_candidates(pool)
    assert not standard
    entry, = api.packet(priority, [])
    assert entry["objects"] == [] and entry["repair_owner_source"] == "unassigned_visual"
    assert entry["subtype"] == subtype and entry["severity_hint"] == 71
    assert entry["facets"][0]["description"] == evidence
    assert entry["facets"][0]["physical_evidence"] == "strongly_suspected"
    assert entry["member"] == "common span"
    assert not api.visual_rows({"f": [observation]}, "visual_region_2", ids)
    for index, presence in [(-2, 1), (-1, 2)]:
        invalid = [index, observation[1], "self", presence, evidence, 60, 0, 1]
        assert not api.visual_rows({"f": [invalid]}, "visual_plausibility", ids)
