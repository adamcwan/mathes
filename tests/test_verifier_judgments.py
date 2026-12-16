"""Evidence and repair policy for the compact verifier."""
from copy import deepcopy

import jsonschema
import pytest

from native3d import hierarchical_issues as h
from native3d import quality_candidates as qc
from native3d import recommendation_priority as scoring
from native3d import report_groups as groups


def pool(subtype="structure", source="visual_region_1", evidence="Interrupted load path"):
    api = qc.Candidates(["unit"], [])
    index = list(h.CATALOG).index(subtype)
    raw = api.visual_rows({"f": [[0, index, "frame", 1, evidence, 75, 1, 1]]}, source, ["unit"])
    return api, api.candidate_pool({source: raw}, 3, 6)[0]


def test_local_evidence_uses_interface_scale_and_excludes_cosmetic_variation():
    for prompt in (qc.LOCAL_PROMPT, qc.REGION_PROMPT):
        assert "continuity" in prompt and "attachment" in prompt
        assert "minor cosmetic details" in prompt
    assert "in this pair" in qc.REGION_PROMPT
    assert "distant structures" in qc.REGION_PROMPT
    api, rows = pool()
    assert api.packet(rows, [])[0]["facets"][0]["description"] == "Interrupted load path"


def judge(decision=1, basis="primary", score=71, subtype="structure", why="Visible gap"):
    api, rows = pool(subtype)
    answer = {"r": [[0, decision, score, why, 1, 1, basis]]}
    jsonschema.validate(answer, api.global_schema(1))
    out, errors = api.decode_global(answer, rows, [])
    assert not errors
    return out[0]


def test_global_can_narrow_claim_without_losing_local_observation():
    api, rows = pool("orientation", evidence="Markings rotated, host may face away")
    assert api.packet(rows, [])[0]["sources"] == ["visual_region_1"]
    out, _ = api.decode_global({"r": [[0, 1, 67, "Markings rotated", 1, 1, "primary"]]}, rows, [])
    assert out[0]["description"] == "Markings rotated"
    assert "host may" in out[0]["facets"][0]["description"]
    assert out[0]["repair_eligible"]


@pytest.mark.parametrize("basis,why,decision", [
    ("visual", "Pedestal reaches the base", "dismiss"),
    ("measured", "All parts are connected at the joint", "dismiss"),
    ("visual", "", "review"), ("uncertain", "Occluded", "review"),
    ("observe", "Slightly different sofa contour", "observe"),
    ("secondary", "Small in the full view", "review"),
])
def test_negative_verdict_needs_counterevidence(basis, why, decision):
    row = judge(0, basis, 12, "shape", why)
    assert row["global_decision"] == decision
    assert not row["repair_eligible"]
    if decision == "observe":
        assert row["presence_assessment"] == "exists"
        ledger = {}
        qc.preserve_backlog(ledger, [row], [row])
        assert not ledger["unresolved_findings"] and not qc.unresolved({}, [row])


def test_duplicate_response_indices_do_not_shift_basis():
    api, rows = pool()
    more = deepcopy(rows[0])
    ans = [[0, 1, 80, "Detached", 1, 1, "primary"], [0, 1, 15, "Tiny", 1, 0, "observe"],
           [1, 2, 0, "Hidden", 0, 0, "uncertain"]]
    decoded, errors = api.decode_global({"r": ans}, rows + [more], [])
    assert "invalid_global_row" in errors
    assert [r["global_decision"] for r in decoded] == ["keep", "review"]


@pytest.mark.parametrize("basis,factor", [("primary", 1), ("moderate", .8),
                                         ("secondary", .6), ("observe", 0)])
def test_impact_class_replaces_broad_focus_after_decay(basis, factor):
    from native3d import advisor_bank
    ledger = {"scene_identity": "target"}
    scoring.configure(ledger, {"parallel": {scoring.FOCUS_KEY: True,
                                             "recommendation_decay": {"enabled": True, "weight": 10}}})
    r = judge(1, basis, 80, "shape")
    iid = advisor_bank.identify(ledger, r)
    advisor_bank.bank(ledger)["attempts"]["a"] = dict(attempt_id="a", issue_instance_id=iid, executed=True)
    result = scoring.priority(ledger, r)
    assert result["priority_score"] == pytest.approx(70 * factor)
    assert result["severity_score"] == 80
    assert result["attempt_penalty"] == 10


def test_empty_slots_never_promote_observations_or_uncertain_collisions():
    for r in (judge(1, "observe", 65, "shape", "Slight sofa profile difference"),
              judge(2, "uncertain", 0, "collision", "Possible contact")):
        r["source_modules"] = ["semantic"]
        groups.admit_collisions([r])
        reserved, other, _ = groups.partition({"collision_merge": True, "semanic_merge": True}, [r], 6)
        assert not reserved and not h.select({}, other, {}, {}, set(), 6)[0]


def test_class_order_used_even_with_both_legacy_switches_off(monkeypatch):
    monkeypatch.setattr(h, "executable", lambda *args: True)
    rows = [judge(1, "secondary", 80, "shape"), judge(1, "primary", 69)]
    for row in rows:
        row.update(scoring.priority({"scene_identity": "target"}, row))
    assert h.select({}, rows, {}, {}, set(), 6)[0] == [rows[1]]


@pytest.mark.parametrize("clear,level", [(1, "confirmed"), (0, "strongly_suspected")])
def test_physical_observation_survives_same_label_merge_without_confirming_host_defect(clear, level):
    api, _ = pool()
    def collect(role, why, flag):
        return api.visual_rows({"f": [[0, 1, "base", 1, why, 67, 1, flag]]}, role, ["unit"])
    raw = {"visual_region_1": collect("visual_region_1", "Reference edge is flush", 1),
           "visual_plausibility": collect("visual_plausibility", "Open band at base", clear)}
    rows, _, _ = api.candidate_pool(raw, 3, 6)
    facts = api.packet(rows, [])[0]["facets"]
    assert len(facts) == 2 and facts[1]["physical_evidence"] == level
    assert facts[0]["description"] == "Reference edge is flush"
    assert not rows[0].get("global_decision")


def test_contact_note_is_not_a_candidate_and_cannot_expand_taxonomy():
    api = qc.Candidates(["item"], [])
    schema = api.plausibility_schema(["item"], 6)
    row = {"scan": "Visible bases and supports meet.", "f": [], "new": []}
    jsonschema.validate(row, schema)
    assert api.visual_rows(row, "visual_plausibility", ["item"]) == []
    row["f"] = [[0, 17, "self", 2, "Absent", 61, 1, 0]]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(row, schema)


def test_semantic_and_collision_get_independent_review_in_crowded_priority_batch():
    from native3d.parallel_verifier import _partition_global_candidates
    visual = [dict(family="pose", subtype="support", issue_id=str(i)) for i in range(10)]
    contact = dict(family="collision", issue_id="c")
    relation = dict(family="pose", subtype="position", source_modules=["semantic"], issue_id="s")
    high, standard = _partition_global_candidates(visual + [contact, relation], max_priority=2)
    assert high == [contact, relation] and standard == visual


def test_crowded_review_protects_fresh_evidence_and_history_without_growing_pool():
    from native3d.measured_candidates import cover_measured
    visual = [dict(issue_id=str(i), family="appearance_geometry", subtype="pattern",
                   source_modules=["visual_region_1"], provisional_severity=65, clear_error=True)
              for i in range(12)]
    relation = dict(issue_id="s", family="pose", relation_checks=[{"facing_angle_deg": 75,
                                                                   "threshold_deg": 60}])
    suspect = dict(issue_id="p", family="pose", source_modules=["visual_plausibility"],
                   subtype="support", provisional_severity=74)
    picked = list(visual)
    changes = cover_measured(picked, visual + [relation, suspect], {"11"})
    assert {c["reason"] for c in changes} == {"semantic", "physical_observation"}
    assert len(picked) == 12 and visual[-1] in picked
    assert relation in picked and suspect in picked


@pytest.mark.parametrize("subtype", ["collision", "orientation", "support", "structure", "background_structure"])
def test_repairable_structural_defect_never_takes_a_second_appearance_discount(subtype):
    row = judge(1, "secondary", 44, subtype)
    result = scoring.priority({"scene_identity": "target", scoring.FOCUS_KEY: True}, row)
    assert result["priority_score"] == result["severity_score"] == 44


def test_stronger_independent_physical_cue_survives_merged_source_without_growing_budget():
    from native3d.measured_candidates import cover_measured
    shared = dict(issue_id="a", family="appearance_geometry", subtype="shape",
                  source_modules=["visual_region_1", "visual_plausibility"],
                  provisional_severity=69, clear_error=True)
    weaker = dict(issue_id="b", family="pose", subtype="scale",
                  source_modules=["visual_region_2"], provisional_severity=58, clear_error=True)
    support = dict(issue_id="c", family="pose", subtype="support",
                   source_modules=["visual_plausibility"], provisional_severity=77, clear_error=False)
    rows = [shared, weaker]
    assert not cover_measured(rows, rows + [support], {"b"})
    audit = cover_measured(rows, rows + [support], set())
    assert rows == [shared, support]
    assert audit == [{"reason": "physical_observation", "admitted": "c", "deferred": "b"}]
    support["provisional_severity"] = weaker["provisional_severity"]
    rows = [weaker]
    assert cover_measured(rows, rows + [support], set()) and rows == [support]
    support["provisional_severity"] = 35
    rows = [weaker]
    assert not cover_measured(rows, rows + [support], set())


def test_minor_cosmetics_cannot_backfill_but_clear_silhouette_and_pose_can():
    faint = judge(1, "secondary", 28, "pattern", "Small variation in surface ribbing")
    assert faint["global_decision"] == "observe"
    assert faint["adjudication_basis"] == "secondary" and faint["presence_assessment"] == "exists"
    assert judge(1, "secondary", 34, "shape")["repair_eligible"]
    assert judge(1, "secondary", 28, "orientation")["repair_eligible"]
    assert judge(1, "primary", 37, "pattern")["repair_eligible"]
    api, rows = pool("shape")
    soft = api.decode_global({"r": [[0, 1, 30, "Slight contour variation", 1, 0, "secondary"]]}, rows, [])[0][0]
    assert soft["global_decision"] == "observe"


def test_short_answer_is_incomplete_and_unexplained_score_is_not_actionable():
    api, rows = pool()
    assert "exactly 2 rows" in api.completion_rule(2)
    verdict = {"r": [[0, 1, 70, "", 1, 1, "primary"]]}
    decoded, errors = api.decode_global(verdict, rows + deepcopy(rows), [])
    assert "incomplete_global_review" in errors
    assert decoded[0]["global_decision"] == "review" and not decoded[0]["repair_eligible"]
