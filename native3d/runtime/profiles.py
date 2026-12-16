"""Host roles, execution profile and release identifiers."""

import hashlib
import json
from pathlib import Path


def perception_role(skill_path):
    path=Path(skill_path);source=path.read_text('utf-8')
    body=source.split('---',2)[2].strip() if source.startswith('---') else source.strip()
    digest=hashlib.sha256(source.encode()).hexdigest()
    instructions=('The following native3d-perception skill is already loaded. Do not spend a separate model/tool turn reading the same file. '
        'Honor the human-selected model/reasoning setting. Keep high as the baseline; medium is an explicitly selected latency comparison, never use low. '
        'Use only the task/result protocol and preserve images as image content.\n\n'+body)
    values={'name':'native3d_perception','description':'Reference-image inventory, graph and rough layout specialist with native self-check and optional automatic reference geometry.',
            'developer_instructions':instructions}
    text='# Generated from native3d-perception/SKILL.md; do not edit instructions here.\n# skill_sha256='+digest+'\n'
    text+='\n'.join(k+' = '+json.dumps(v,ensure_ascii=False) for k,v in values.items())+'\n'
    return text,digest


def verifier_role(skill_path):
    """Keep the optional report interpreter consistent with fixed API routing."""
    path=Path(skill_path);source=path.read_text('utf-8')
    body=source.split('---',2)[2].strip() if source.startswith('---') else source.strip()
    digest=hashlib.sha256(source.encode()).hexdigest()
    values={'name':'native3d_verifier',
        'description':'Interpret independent fixed API verification evidence and limitations; normal verification runs in the service.',
        'developer_instructions':'The native3d-verifier skill below is already loaded. Normal verify_scene uses the service fixed API workflow; do not invoke the legacy exploration/submission loop or add another summary agent. If explicitly delegated to interpret an existing report, use its evidence and coverage without editing the scene.\n\n'+body}
    text='# Generated from native3d-verifier/SKILL.md; do not edit instructions here.\n# skill_sha256='+digest+'\n'
    text+='\n'.join(k+' = '+json.dumps(v,ensure_ascii=False) for k,v in values.items())+'\n'
    return text,digest


def enabled(service_or_config):
    config=(service_or_config if isinstance(service_or_config,dict) else
            getattr(getattr(service_or_config,'specialists',None),'config',{}))
    return config.get('harness_protocol')=='native_assisted_build_v1'


RELEASE_ID = 'mathes_0_1_0'
IMPLEMENTATION_REVISION = 'mathes_assisted_v1'
