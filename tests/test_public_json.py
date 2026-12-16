import json
import pytest
from native3d.public_json import load_assessment_json


def test_only_missing_container_delimiter_is_recovered_without_changes():
    schema={'properties':{'decisions':{},'experience':{}}}
    result,edits=load_assessment_json('{"decisions":[[0,"keep"],"experience":{"ok":true}}',schema)
    assert result=={'decisions':[[0,'keep']],'experience':{'ok':True}}
    assert edits==[{'offset':24,'insert':']','reason':'close_top_level_array_before_next_property'}]


def test_missing_values_and_truncation_are_not_invented():
    for raw in ['{"decisions":[[0,','{"decisions":,"experience":{}}','{"decisions":[[0,"keep"]']:
        with pytest.raises(json.JSONDecodeError):load_assessment_json(raw,{'properties':{'decisions':{},'experience':{}}})


def test_quoted_property_text_is_never_rewritten():
    raw=json.dumps({'decisions':[[0,'Text with ,"experience": and [brackets]']], 'experience':{}})
    result,edits=load_assessment_json(raw,{'properties':{'decisions':{},'experience':{}}})
    assert edits==[] and result['decisions'][0][1]=='Text with ,"experience": and [brackets]'
