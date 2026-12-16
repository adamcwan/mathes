"""Metadata-only MCP invocation journal. Never logs arguments, code or pixels."""
import json
import time
import uuid
from .storage import locked


class ToolJournal:
    def __init__(self,runs_root):self.folder=runs_root/'_runtime'

    def start(self,name,kwargs):
        event={'call_id':uuid.uuid4().hex,'tool':name,'started_at':time.time()}
        for key in ('run_id','task_id','batch_id','observation_id'):
            value=kwargs.get(key)
            if isinstance(value,str) and len(value)<=80:event[key]=value
        if isinstance(kwargs.get('timeout_seconds'),(int,float)):event['timeout_seconds']=kwargs['timeout_seconds']
        return event

    def finish(self,event,status):
        event={**event,'finished_at':time.time(),'status':status}
        self.folder.mkdir(parents=True,exist_ok=True)
        with locked(self.folder/'tool_calls.lock'):
            with (self.folder/'tool_calls.jsonl').open('a',encoding='utf-8') as out:
                out.write(json.dumps(event,ensure_ascii=False)+'\n')
