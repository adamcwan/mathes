"""One Creator inference, with local argument validation instead of CLI repair.

The CLI's --json-schema transport can run additional formatting model turns,
even with --max-turns 1. The shared gateway already validates the returned tool
name and all arguments locally. Keep that validation; supply the wire envelope
in the prompt and do not ask the CLI to reformat it using another model call.
"""


def install(gateway):
    original=gateway._instruction

    def instruction(functions):
        text=original(functions)
        if not functions:return text
        return (text+'\n\nOUTPUT WIRE FORMAT (required): Return exactly one raw JSON object, '
            'without markdown, using the outer keys "tool" and "arguments". '
            '"tool" is the selected function name as a string; do NOT use an outer "name" key. '
            '"arguments" is the complete nested parameter object for that function, '
            'not a JSON-encoded string. An optional "thought" must be one short public rationale. '
            'Do not execute any tool. The external caller parses and validates this object locally. '
            'Example envelope: {"tool":"'+functions[0]['name']+'","arguments":{...}}. '
            'Replace {...} with all required real arguments from the supplied function schema.')

    gateway._instruction=instruction
