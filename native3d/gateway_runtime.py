"""Background task launch and request-delivery diagnostics."""
import base64
import json
import os
import subprocess


def detach(command,folder):
    """Break away from caller job; WMI creation is a hidden, user-owned fallback."""
    if os.name!='nt':
        with (folder/'supervisor.log').open('a',encoding='utf-8') as log:
            p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        return p.pid,'new_session'
    flags=0x00000008|0x00000200|0x01000000 # detached, new group, breakaway
    try:
        with (folder/'supervisor.log').open('a',encoding='utf-8') as log:
            p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=flags)
        return p.pid,'windows_breakaway'
    except OSError as exc:
        if exc.winerror not in (5,87):raise
    # WMI's provider creates the process outside the transient tool job. No
    # secrets appear in CommandLine: only an owned, validated spec file path.
    cmd=subprocess.list2cmdline(command).replace("'","''")
    script=("$ErrorActionPreference='Stop'; "
        "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; "
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
        "@{CommandLine='"+cmd+"';ProcessStartupInformation=$s}; "
        "$r | Select-Object ReturnValue,ProcessId | ConvertTo-Json -Compress")
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',
                           base64.b64encode(script.encode('utf-16-le')).decode('ascii')],
                          capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:value=json.loads(result.stdout.strip())
    except ValueError:raise RuntimeError('E_GATEWAY_DETACH: WMI launch failed; inspect local supervisor log')
    if result.returncode or value.get('ReturnValue')!=0:
        raise RuntimeError('E_GATEWAY_DETACH: process creation rejected: '+str(value.get('ReturnValue')))
    return int(value['ProcessId']),'windows_wmi'


def connection_evidence(exc):
    """A connect failure is known-unsent; read/write/timeout failures stay unknown."""
    chain=[];current=exc;unsent=False;seen=set()
    while current is not None and id(current) not in seen and len(chain)<6:
        seen.add(id(current));name=type(current).__name__
        row={'type':name}
        for field in ('errno','winerror'):
            value=getattr(current,field,None)
            if value is not None:row[field]=value
        chain.append(row)
        # httpx/httpcore ConnectError indicates connection establishment failed,
        # unlike ReadError/WriteError/RemoteProtocolError after bytes were sent.
        if name=='ConnectError' or isinstance(current,ConnectionRefusedError):unsent=True
        current=current.__cause__ or current.__context__
    return {'exception_chain':chain,'request_delivery':'not_sent' if unsent else 'unknown',
            'unknown_outcome':not unsent}
