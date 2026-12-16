"""Validate proposed external actions before dispatch, regardless of model/provider."""
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

def validate_decision(decision,tools):
    choices={t['function']['name']:t['function']['parameters'] for t in tools}
    if decision.tool not in choices:
        raise ValueError(f'E_UNAVAILABLE_ACTION: {decision.tool} was not offered in this request')
    try:Draft202012Validator(choices[decision.tool]).validate(decision.arguments)
    except ValidationError as exc:
        raise ValueError(f'E_INVALID_ACTION_ARGUMENTS: {exc.message}') from exc
