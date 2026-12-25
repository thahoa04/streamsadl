"""Bundle all 7 verified results/*.json into web/data.js for zero-CORS standalone viewing."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
WEB = ROOT / "web"
WEB.mkdir(exist_ok=True)


def main() -> None:
    payload = {
        "bench1": json.load(open(RES / "bench1_bn_meandrift.json")),
        "bench2": json.load(open(RES / "bench2_nonbn_sparse.json")),
        "bench3": json.load(open(RES / "bench3_smallbatch_online.json")),
        "bench4": json.load(open(RES / "bench4_mlx_speed.json")),
        "bench5": json.load(open(RES / "bench5_cuda_amp_highd.json")),
        "bench6": json.load(open(RES / "bench6_official_tworoom_cuda.json")),
        "bench7": json.load(open(RES / "bench7_blockdiag_scaling.json")),
    }
    out = WEB / "data.js"
    out.write_text("window.STREAMSADL_DATA = " + json.dumps(payload, indent=2) + ";\n", encoding="utf-8")
    print(f"Bundled 7 real benchmark suites -> {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
