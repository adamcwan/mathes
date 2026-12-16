"""A valid visual branch remains comparable when unrelated geometry is partial."""
from pathlib import Path

def eligible_visual(report):
    if report.get('stale') or report.get('status') not in ('completed','partial'):return False
    if report.get('branches',{}).get('visual',{}).get('status')!='completed':return False
    return any(e.get('evidence_id')=='visual_current' and e.get('path') and Path(e['path']).is_file()
               for e in report.get('evidence',[]))

def select_baseline(reports,ancestors):
    return next((r['verified_version'] for r in reversed(reports)
        if r.get('verified_version') in ancestors and eligible_visual(r)),None)
