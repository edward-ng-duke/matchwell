import pytest
import yaml

from matchmaker.dictionary import (
    DictionaryError,
    FieldType,
    UnknownFieldError,
    Visibility,
    load_dictionary,
)


def test_loads_default_dictionary():
    d = load_dictionary()
    assert d.get("education").type is FieldType.ORDERED_ENUM
    assert d.get("religion").default_visibility is Visibility.ASK_FIRST
    assert d.get("age").derived_from == "birth_year"
    assert len(d.get("district").options) == 16
    assert len(d.get("hometown").options) == 35


def test_required_and_ask_at_intake_sets():
    d = load_dictionary()
    required = {k for k, f in d.fields.items() if f.required_for_pool}
    assert required == {"nickname", "gender", "birth_year", "height_cm", "education", "occupation",
                        "industry", "district", "marital_status", "has_children", "relationship_goal"}
    assert {k for k, f in d.fields.items() if f.ask_at_intake} == {"weight_kg", "income_wan", "assets_wan"}


def test_option_rank_orders_education():
    d = load_dictionary()
    assert d.option_rank("education", "master") > d.option_rank("education", "bachelor")


def test_unknown_field_raises():
    with pytest.raises(UnknownFieldError):
        load_dictionary().get("shoe_size")


def test_every_field_has_chinese_label_and_yes_no_stay_strings():
    d = load_dictionary()
    assert all(f.label and f.label != f.key for f in d.fields.values())
    # YAML 1.1 会把裸写的 yes/no 读成布尔值，这里确认字典里是字符串
    assert d.get("wants_children").options == ["yes", "no", "open"]


def _write(tmp_path, fields):
    path = tmp_path / "dict.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "fields": fields}, allow_unicode=True), encoding="utf-8")
    return path


@pytest.mark.parametrize("fields", [
    # enum 没有 options
    {"gender": {"label": "性别", "type": "enum"}},
    # derived_from 指向不存在的字段
    {"age": {"label": "年龄", "type": "number", "derived_from": "birth_year"}},
    # 同时给了 tolerance 和 tolerance_ratio
    {"height_cm": {"label": "身高", "type": "number", "tolerance": 5, "tolerance_ratio": 0.3}},
])
def test_rejects_malformed_dictionary(tmp_path, fields):
    with pytest.raises(DictionaryError):
        load_dictionary(_write(tmp_path, fields))


def test_option_rank_rejects_non_ordered_and_unknown_option():
    d = load_dictionary()
    with pytest.raises(DictionaryError):
        d.option_rank("gender", "male")
    with pytest.raises(DictionaryError):
        d.option_rank("education", "phd")


def test_option_labels_cover_every_option_and_display_helper():
    d = load_dictionary()
    for f in d.fields.values():
        if f.options:
            assert set(f.option_labels) == set(f.options), f.key
    assert d.display("district", "xuhui") == "徐汇"
    assert d.display("interests", ["coffee", "hiking"]) == "咖啡、徒步"
    assert d.display("has_pet", True) == "是" and d.display("has_pet", False) == "否"
    assert d.display("height_cm", 175) == "175" and d.display("income_wan", 30.5) == "30.5"


def test_option_labels_must_name_real_options(tmp_path):
    fields = {"gender": {"label": "性别", "type": "enum", "options": ["male", "female"],
                         "option_labels": {"male": "男", "other": "其他"}}}
    with pytest.raises(DictionaryError):
        load_dictionary(_write(tmp_path, fields))
