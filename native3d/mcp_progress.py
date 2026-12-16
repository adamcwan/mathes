"""Protocol progress while a single tool runs; no model polling or reruns."""
import asyncio
import time


async def run_with_progress(fn,args,kwargs,context,invocation,interval=20):
    task=asyncio.create_task(asyncio.to_thread(fn,*args,**kwargs));start=time.monotonic()
    try:
        meta=context.request_context.meta if context is not None else None
        token=getattr(meta,'progressToken',None)
    except (ValueError,AttributeError):token=None
    invocation.update(client_progress_token=token is not None,progress_notifications_sent=0)
    try:
        while True:
            done,_=await asyncio.wait({task},timeout=interval)
            if done:return task.result()
            if token is not None:
                try:
                    await context.report_progress(time.monotonic()-start,message='Progress notification only; it does not restart this operation or submit extra inference.')
                    invocation['progress_notifications_sent']+=1
                except Exception:
                    invocation['progress_notification_failed']=True;token=None
    except asyncio.CancelledError:
        task.cancel();raise
