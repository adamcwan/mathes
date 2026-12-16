"""Parse local credential files without treating a human label as a token."""
import json
from pathlib import Path

FIELDS = {'api_key', 'apikey', 'key', 'token', 'hunyuan3d',
          'hunyuan3d_api_key', 'openrouter_api_key'}


def read_credential(path):
    text = Path(path).read_text(encoding='utf-8-sig').strip()
    if not text:
        raise ValueError('Empty credential file')
    if text.startswith('{'):
        data = json.loads(text)
        candidates = [str(v).strip() for k, v in data.items()
                      if k.lower() in FIELDS and isinstance(v, str) and v.strip()]
    else:
        lines = [line.strip() for line in text.splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]
        candidates = []
        for line in lines:
            name, separator, value = line.partition('=')
            if separator and name.strip().lower() in FIELDS:
                candidates.append(value.strip().strip('\"\''))
            elif line.strip('\"\'').startswith('sk-'):
                candidates.append(line.strip('\"\''))
        if not candidates and len(lines) == 1:
            candidates = [lines[0].strip('\"\'')]
    candidates = list(dict.fromkeys(x for x in candidates if x))
    if len(candidates) != 1:
        raise ValueError('Credential file must contain exactly one unambiguous token')
    return candidates[0]
