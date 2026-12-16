"""Install the pinned optional text encoder. Only this setup command downloads files."""
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native3d.advisor.similarity import FILES, MODEL, MODEL_DIR, REVISION, _MiniLM


def main():
    directory = Path(os.environ.get('MATHES_ADVISOR_DIR', MODEL_DIR))
    for name, checksum in FILES.items():
        dest = directory / name
        if dest.is_file() and sha256(dest.read_bytes()).hexdigest() == checksum:
            continue
        with urlopen(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}', timeout=60) as r:
            data = r.read(24 * 1024 * 1024)
        if sha256(data).hexdigest() != checksum:
            raise ValueError(f'Unexpected checksum for {name}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            f.write(data)
        os.replace(f.name, dest)
    v = _MiniLM()(['lighting intensity'], None)[0]
    print(f'CPU encoder ready ({len(v)} dimensions) in {directory}')


if __name__ == '__main__':
    main()
