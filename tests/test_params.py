import pytest
import yaml
from pydantic import ValidationError

from matchmaker.params import DEFAULT_PARAMS_PATH, Params, load_params


def test_params_defaults_match_prd_14_5():
    p = load_params()
    assert (p.max_active_matches, p.decision_hours, p.alpha, p.min_mutual_score) == (3, 48, 0.7, 0.6)
    assert (p.min_pool_per_gender, p.max_pairings_per_pair, p.declined_soft_satisfaction) == (100, 2, 0.25)


def test_params_file_lists_every_param_with_default_values():
    raw = yaml.safe_load(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
    assert set(raw) == set(Params.model_fields)
    assert load_params() == Params()


def test_params_unknown_key_rejected(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump({"alhpa": 0.5}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_params(path)


def test_params_partial_file_keeps_defaults(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("alpha: 0.5\n", encoding="utf-8")
    p = load_params(path)
    assert p.alpha == 0.5
    assert p.model_dump(exclude={"alpha"}) == Params().model_dump(exclude={"alpha"})


def test_params_empty_file_is_all_defaults(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("", encoding="utf-8")
    assert load_params(path) == Params()
