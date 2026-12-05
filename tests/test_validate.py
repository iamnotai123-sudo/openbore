from openbore.synthetic import generate
from openbore.validate import has_errors, validate


def test_clean_data_has_no_issues():
    issues = validate(generate())
    assert issues.empty, issues


def test_injected_errors_detected():
    issues = validate(generate(inject_errors=True))
    found = set(zip(issues.code, issues.borehole_id))
    assert ("LL_LT_PL", "BH02") in found
    assert ("GRAIN_SUM", "BH04") in found
    assert ("DEPTH_OVERLAP", "BH05") in found
    assert ("MISSING_WATER_TABLE", "BH06") in found
    assert ("MISSING_HAMMER_ENERGY", "BH03") in found
    assert has_errors(issues)


def test_refusal_flag_validation():
    m = generate()
    m.spt.loc[0, "refusal"] = 2
    assert "SPT_REFUSAL_FLAG" in set(validate(m).code)
