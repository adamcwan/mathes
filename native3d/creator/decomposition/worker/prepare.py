"""Number multiview candidates. The seed marker also releases the GeoSAM2 worker."""

import sys
from pathlib import Path

from segmentation.candidates import propose
from segmentation.evidence import frame, fusion

if __name__ == "__main__":
    d = Path(sys.argv[2])
    if sys.argv[1] == "propose":
        propose(d)
        frame(d)
    else:
        fusion(d)
