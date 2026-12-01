"""Compare fused LayerNorm + AdaLN scale/shift with the eager chain.

Example: python benchmark/bench_layernorm_scale_shift.py --case 3680,4096
"""

import argparse
import importlib.metadata
import json

import torch
import torch.nn.functional as F
import triton
from _bench import require_arch
from sgl_kernel import layernorm_scale_shift

# (rows = seq_len with batch 1, hidden): small, medium and large DiT blocks. The first group has few rows and a
# wide hidden dimension (one work-group per row must not leave the device idle); the rest are real DiT shapes.
DEFAULT_CASES = [
    (1, 3072),
    (1, 4096),
    (1, 8192),
    (8, 4096),
    (8, 8192),
    (64, 8192),
    (256, 4096),
    (257, 4096),
    (19, 4096),
    (128, 3072),
    (920, 4096),
    (3600, 3072),
    (3680, 4096),
    (7360, 4096),
    (16464, 5120),
    (32760, 5120),
    (16464, 8192),
]


def parse_case(text):
    try:
        seq_len, hidden = map(int, text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("case must be seq_len,hidden") from exc
    if seq_len <= 0 or not 0 < hidden <= 8192:
        raise argparse.ArgumentTypeError(
            "seq_len must be positive and hidden must be in 1..8192"
        )
    return seq_len, hidden


def measure_ms(fn, warmup, rep):
    median_ms, _, _ = triton.testing.do_bench(
        fn, warmup=warmup, rep=rep, quantiles=[0.5, 0.2, 0.8]
    )
    return median_ms


def run_case(seq_len, hidden, warmup, rep, check):
    x = torch.randn(1, seq_len, hidden, device="xpu", dtype=torch.bfloat16)
    packed = torch.randn(1, 1, 2 * hidden, device="xpu", dtype=torch.bfloat16)
    scale, shift = packed.chunk(2, dim=-1)

    def fused():
        return layernorm_scale_shift(x, scale, shift, eps=1e-6)

    def eager():
        return F.layer_norm(x, (hidden,), eps=1e-6) * (1 + scale) + shift

    # Same check as tests/test_layernorm_scale_shift.py before timing: the fused op equals the eager chain.
    if check == "exact":
        torch.testing.assert_close(fused(), eager(), rtol=0, atol=0)
    elif check == "close":
        torch.testing.assert_close(fused(), eager(), atol=5e-2, rtol=3e-2)
    fused_ms = measure_ms(fused, warmup, rep)
    eager_ms = measure_ms(eager, warmup, rep)
    # read x + write out once is the floor for this op
    traffic_gb = 2 * x.numel() * x.element_size() / 1e9
    return {
        "seq_len": seq_len,
        "hidden": hidden,
        "dtype": "bf16",
        "device": torch.xpu.get_device_name(0),
        "torch": torch.__version__,
        "sglang_kernel_xpu": importlib.metadata.version("sglang-kernel-xpu"),
        "warmup_ms": warmup,
        "rep_ms": rep,
        "fused_ms": round(fused_ms, 5),
        "eager_ms": round(eager_ms, 5),
        "fused_gbps": round(traffic_gb / (fused_ms / 1e3), 1),
        "speedup_vs_eager": round(eager_ms / fused_ms, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", type=parse_case)
    parser.add_argument("--warmup", type=int, default=25, help="warmup time in ms")
    parser.add_argument("--rep", type=int, default=100, help="measurement time in ms")
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument(
        "--check",
        choices=["exact", "close", "none"],
        default="exact",
        help="numeric check against the eager chain before timing (use close/none for older kernels)",
    )
    args = parser.parse_args()
    if args.warmup < 1 or args.rep < 1:
        parser.error("warmup and rep must be positive")
    if not torch.xpu.is_available():
        parser.error("XPU is required")
    require_arch("xe20")
    torch.manual_seed(args.seed)
    for seq_len, hidden in args.case or DEFAULT_CASES:
        print(
            json.dumps(run_case(seq_len, hidden, args.warmup, args.rep, args.check)),
            flush=True,
        )


if __name__ == "__main__":
    main()
