"""Disposable CPU-only review worker. No provider, model, scene or session writes."""
import faulthandler
import json
import sys
from pathlib import Path


def main():
    request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    folder = Path(request['folder'])
    with (folder / 'review_worker_trace.log').open('a', encoding='utf-8') as trace:
        faulthandler.enable(file=trace)
        faulthandler.dump_traceback_later(5, repeat=True, file=trace)
        try:
            from native3d.runtime.storage import write
            from native3d.perception.review.preview import prepare
            summary, _ = prepare(folder, request['data'], request['revision'],
                                 request['deadline_epoch'], request['refine_timeout_seconds'])
            write(folder / 'review_worker_result.json', {'ok': True, 'summary': summary})
        finally:
            faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    main()
