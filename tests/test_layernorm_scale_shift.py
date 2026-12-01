"""Correctness and contract checks for LayerNorm with AdaLN scale and shift.

The op equals the eager chain ``F.layer_norm(x) * (1 + scale) + shift`` value for value (zero tolerance, compared
with ``torch.equal``) for aligned rows whose hidden size is a multiple of 4 in [256, 8192] (see
``layernorm_scale_shift`` for the reduction geometry it reproduces). Other shapes and unaligned views take a
different path with fp32 statistics and a single rounding; they are checked against a float64 reference.

There is no index operand, so there is no index-out-of-bounds case; the bounds that exist are the per-batch
modulation rows (``scale`` / ``shift`` hold one row per batch element) and the hidden-size limit, both covered below.
"""

import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import layernorm_scale_shift

pytestmark = pytest.mark.arch("xe20")

DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def reference(x, scale, shift, weight, bias, eps):
    """The same math in float64 on the host with no intermediate rounding, cast once at the end.

    fp32 ``F.layer_norm`` is not a usable reference for rows whose mean dwarfs their spread (its
    error there exceeds a percent of the spread), so the check is done against the exact value.
    """
    hidden = x.shape[-1]
    y = F.layer_norm(x.double().cpu(), (hidden,), eps=eps)
    if weight is not None:
        y = y * weight.double().cpu()
    if bias is not None:
        y = y + bias.double().cpu()
    y = y * (1 + scale.double().cpu().reshape(-1, 1, hidden))
    if shift is not None:
        y = y + shift.double().cpu().reshape(-1, 1, hidden)
    return y.to(x.dtype).to(x.device)


def eager_chain(x, scale, shift, weight, bias, eps):
    """The chain the op replaces, evaluated by torch on the same device (one rounding per op)."""
    hidden = x.shape[-1]
    y = F.layer_norm(x, (hidden,), weight, bias, eps)
    y = y * (1 + (scale if scale.numel() == hidden else scale.reshape(-1, 1, hidden)))
    if shift is not None:
        y = y + (shift if shift.numel() == hidden else shift.reshape(-1, 1, hidden))
    return y.to(x.dtype)


def make_inputs(
    batch,
    seq_len,
    hidden,
    dtype,
    param_dtype=None,
    per_batch=False,
    shift=True,
    affine=False,
):
    param_dtype = param_dtype or dtype
    x = torch.randn(batch, seq_len, hidden, device="xpu", dtype=dtype)
    mod_shape = (batch, 1, hidden) if per_batch else (hidden,)
    scale = (torch.randn(mod_shape, device="xpu") * 0.5).to(param_dtype)
    shift = (
        (torch.randn(mod_shape, device="xpu") * 0.5).to(param_dtype) if shift else None
    )
    weight = (
        (torch.randn(hidden, device="xpu") * 0.5 + 1).to(param_dtype)
        if affine
        else None
    )
    bias = (torch.randn(hidden, device="xpu") * 0.5).to(param_dtype) if affine else None
    return x, scale, shift, weight, bias


def assert_matches_reference(actual, expected):
    # Gross-correctness guard against the exact value. The eager chain rounds after every op (a few units of the
    # output dtype), and the op reproduces that on the exact path, so the bound is a few units, not half of one.
    rtol, atol = {
        torch.bfloat16: (3e-2, 5e-2),
        torch.float16: (5e-3, 8e-3),
        torch.float32: (1e-5, 5e-6),
    }[actual.dtype]
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden", [96, 130, 255, 3072, 4096, 5120, 8192])
@pytest.mark.parametrize("batch,seq_len", [(1, 1), (1, 33), (2, 17)])
def test_matches_reference(dtype, hidden, batch, seq_len):
    torch.manual_seed(hidden + seq_len)
    x, scale, shift, _, _ = make_inputs(batch, seq_len, hidden, dtype)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert out.dtype == dtype and out.shape == x.shape
    assert_matches_reference(out, reference(x, scale, shift, None, None, 1e-6))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "modulation_shape", ["hidden", "batch_1_hidden", "batch_hidden"]
)
@pytest.mark.parametrize("with_shift", [True, False])
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("param_dtype", [None, torch.float32])
def test_operand_variants(dtype, modulation_shape, with_shift, affine, param_dtype):
    torch.manual_seed(7)
    batch, seq_len, hidden = 2, 19, 512
    x, scale, shift, weight, bias = make_inputs(
        batch,
        seq_len,
        hidden,
        dtype,
        param_dtype,
        modulation_shape != "hidden",
        with_shift,
        affine,
    )
    if modulation_shape == "batch_hidden":
        scale = scale.reshape(batch, hidden)
        shift = shift.reshape(batch, hidden) if shift is not None else None
    out = layernorm_scale_shift(x, scale, shift, weight, bias, eps=1e-5)
    assert_matches_reference(out, reference(x, scale, shift, weight, bias, 1e-5))


# Real DiT shapes, then a sweep over hidden sizes (one per work-group geometry) and row counts around the EU count.
EXACT_HIDDEN = [256, 768, 1024, 3072, 3840, 4096, 5120, 8192]
EXACT_ROWS = [(1, 1), (1, 256), (1, 257), (2, 300)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "batch,seq_len,hidden",
    [
        (1, 3680, 4096),
        (1, 3600, 3072),
        (1, 7360, 4096),
        (2, 1800, 3072),
        (1, 16464, 5120),
    ],
)
def test_bit_exact_on_model_shapes(dtype, batch, seq_len, hidden):
    torch.manual_seed(11)
    x, scale, shift, _, _ = make_inputs(batch, seq_len, hidden, dtype, per_batch=True)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert torch.equal(out, eager_chain(x, scale, shift, None, None, 1e-6))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden", EXACT_HIDDEN)
@pytest.mark.parametrize("batch,seq_len", EXACT_ROWS)
def test_bit_exact_hidden_and_row_sweep(dtype, hidden, batch, seq_len):
    torch.manual_seed(hidden + seq_len)
    x, scale, shift, _, _ = make_inputs(batch, seq_len, hidden, dtype)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert torch.equal(out, eager_chain(x, scale, shift, None, None, 1e-6))


@pytest.mark.parametrize(
    "batch,seq_len,hidden", [(1, 1, 8192), (1, 4, 4096), (2, 3, 6144), (1, 8, 8192)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bit_exact_with_few_rows_and_wide_hidden(dtype, batch, seq_len, hidden):
    torch.manual_seed(17)
    x, scale, shift, _, _ = make_inputs(batch, seq_len, hidden, dtype, per_batch=True)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert torch.equal(out, eager_chain(x, scale, shift, None, None, 1e-6))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "modulation_shape", ["hidden", "batch_1_hidden", "batch_hidden"]
)
@pytest.mark.parametrize("with_shift", [True, False])
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("hidden,seq_len", [(3072, 19), (4096, 300)])
def test_bit_exact_operand_variants(
    dtype, modulation_shape, with_shift, affine, hidden, seq_len
):
    torch.manual_seed(7)
    batch = 2
    x, scale, shift, weight, bias = make_inputs(
        batch,
        seq_len,
        hidden,
        dtype,
        None,
        modulation_shape != "hidden",
        with_shift,
        affine,
    )
    if modulation_shape == "batch_hidden":
        scale = scale.reshape(batch, hidden)
        shift = shift.reshape(batch, hidden) if shift is not None else None
    out = layernorm_scale_shift(x, scale, shift, weight, bias, eps=1e-5)
    assert torch.equal(out, eager_chain(x, scale, shift, weight, bias, 1e-5))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp32_modulation_rounds_once_like_the_promoted_eager_chain(dtype):
    """fp32 scale/shift promote the eager chain to fp32: LayerNorm rounds to `dtype`, the rest is fp32, cast at the end."""
    torch.manual_seed(19)
    x, scale, shift, _, _ = make_inputs(1, 300, 3072, dtype, param_dtype=torch.float32)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert out.dtype == dtype
    expected = F.layer_norm(x, (3072,), eps=1e-6).float() * (1 + scale) + shift
    assert torch.equal(out, expected.to(dtype))


def test_each_batch_reads_its_own_modulation_row():
    """Rows of batch b use row b of scale/shift, including the last batch and the last row of the last batch."""
    torch.manual_seed(23)
    batch, seq_len, hidden = 5, 7, 1024
    x = torch.randn(batch, seq_len, hidden, device="xpu", dtype=torch.bfloat16)
    scale = torch.randn(batch, 1, hidden, device="xpu", dtype=torch.bfloat16)
    shift = torch.randn(batch, 1, hidden, device="xpu", dtype=torch.bfloat16)
    out = layernorm_scale_shift(x, scale, shift)
    for b in range(batch):
        row = layernorm_scale_shift(x[b : b + 1].contiguous(), scale[b], shift[b])
        assert torch.equal(out[b : b + 1], row)
    # changing only the last batch's modulation changes only the last batch's output
    scale2 = scale.clone()
    scale2[-1] += 1
    out2 = layernorm_scale_shift(x, scale2, shift)
    assert torch.equal(out2[:-1], out[:-1]) and not torch.equal(out2[-1], out[-1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "offset,spread", [(0.0, 1.0), (0.0, 50.0), (200.0, 1.0), (1000.0, 0.01)]
)
def test_large_mean_and_magnitude(dtype, offset, spread):
    """fp32 statistics: a mean far above the spread must not wreck the result.

    The op reproduces torch-xpu's Welford statistics, so it is exactly as accurate as eager LayerNorm; for fp32 rows
    whose mean is 1e5 times their spread that is a few percent (the float64 reference is the exact value).
    """
    torch.manual_seed(3)
    x = (torch.randn(2, 9, 1024, device="xpu") * spread + offset).to(dtype)
    scale = torch.randn(1024, device="xpu").to(dtype)
    out = layernorm_scale_shift(x, scale, None, eps=1e-6)
    expected = reference(x, scale, None, None, None, 1e-6)
    tol = 2e-2 if dtype == torch.bfloat16 else (1e-4 if spread >= 1 else 5e-2)
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)


def test_constant_rows():
    x = torch.full((1, 4, 256), 3.0, device="xpu", dtype=torch.bfloat16)
    scale = torch.randn(256, device="xpu", dtype=torch.bfloat16)
    shift = torch.randn(256, device="xpu", dtype=torch.bfloat16)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    torch.testing.assert_close(out, shift.expand_as(out), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "offset,spread",
    [(0.0, 1e4), (0.0, 1e-3), (1000.0, 0.01), (-300.0, 3.0), (0.0, 0.0)],
)
@pytest.mark.parametrize("hidden,seq_len", [(1024, 33), (4096, 300), (5120, 20)])
def test_bit_exact_on_extreme_rows(dtype, offset, spread, hidden, seq_len):
    """Large magnitudes, tiny spreads, a mean far above the spread and constant rows still equal the eager chain."""
    torch.manual_seed(29)
    x = (torch.randn(1, seq_len, hidden, device="xpu") * spread + offset).to(dtype)
    scale = torch.randn(hidden, device="xpu").to(dtype)
    shift = torch.randn(hidden, device="xpu").to(dtype)
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert torch.equal(out, eager_chain(x, scale, shift, None, None, 1e-6))


def test_unaligned_views_use_a_narrower_vector_width():
    torch.manual_seed(5)
    buffer = torch.randn(1, 1 + 12 * 512, device="xpu", dtype=torch.bfloat16)
    x = buffer[:, 1:].view(1, 12, 512)  # one element past a 16-byte boundary
    mod = torch.randn(1 + 2 * 512, device="xpu", dtype=torch.bfloat16)
    scale, shift = mod[1:513], mod[513:]
    out = layernorm_scale_shift(x, scale, shift, eps=1e-6)
    assert_matches_reference(out, reference(x, scale, shift, None, None, 1e-6))


def test_inputs_are_not_modified():
    x, scale, shift, weight, bias = make_inputs(
        2, 5, 256, torch.bfloat16, per_batch=True, affine=True
    )
    copies = [t.clone() for t in (x, scale, shift, weight, bias)]
    layernorm_scale_shift(x, scale, shift, weight, bias)
    for original, copy in zip((x, scale, shift, weight, bias), copies):
        assert torch.equal(original, copy)


def test_runs_on_the_current_stream():
    """The op reads data produced on the current stream and the consumer sees its result in stream order."""
    torch.manual_seed(13)
    side = torch.xpu.Stream()
    x, scale, shift, _, _ = make_inputs(1, 4096, 4096, torch.bfloat16)
    with torch.xpu.stream(side):
        x = x * 2 + 1  # produced on `side`
        out = layernorm_scale_shift(x, scale, shift)
        total = out.float().sum()
    torch.xpu.synchronize()
    expected = reference(x, scale, shift, None, None, 1e-6).float().sum()
    torch.testing.assert_close(total, expected, rtol=1e-2, atol=1.0)


@pytest.mark.parametrize("shape", [(0, 4, 128), (2, 0, 128), (0, 0, 4096)])
def test_empty_input(shape):
    x = torch.empty(*shape, device="xpu", dtype=torch.bfloat16)
    scale = torch.randn(shape[-1], device="xpu", dtype=torch.bfloat16)
    out = layernorm_scale_shift(x, scale)
    assert out.shape == x.shape and out.dtype == x.dtype


def valid_call(**override):
    """A valid call; each rejection test changes exactly one of its operands or conditions."""
    torch.manual_seed(37)
    x, scale, shift, weight, bias = make_inputs(2, 8, 128, torch.bfloat16, affine=True)
    args = dict(x=x, scale=scale, shift=shift, weight=weight, bias=bias, eps=1e-6)
    args.update(override)
    return args


def test_valid_call_is_accepted():
    out = layernorm_scale_shift(**valid_call())
    assert out.shape == (2, 8, 128)


def _wide(hidden):
    return torch.randn(1, 2, hidden, device="xpu", dtype=torch.bfloat16)


REJECTED = {
    "x rank": (lambda a: dict(x=a["x"].view(16, 128)), "3D tensor"),
    "x not contiguous": (lambda a: dict(x=a["x"].transpose(0, 1)), "contiguous"),
    "x dtype": (lambda a: dict(x=a["x"].double()), "dtype"),
    "x on cpu": (lambda a: dict(x=a["x"].cpu()), "XPU"),
    "scale dtype": (lambda a: dict(scale=a["scale"].double()), "dtype"),
    "scale numel": (lambda a: dict(scale=a["scale"][:64]), "hidden"),
    "scale not contiguous": (
        lambda a: dict(
            scale=torch.randn(2, 256, device="xpu", dtype=torch.bfloat16)[:, ::2][0]
        ),
        "contiguous",
    ),
    "scale on cpu": (lambda a: dict(scale=a["scale"].cpu()), "XPU"),
    "shift dtype": (lambda a: dict(shift=a["shift"].float()), "dtype"),
    "shift numel": (lambda a: dict(shift=a["shift"].repeat(3)), "hidden"),
    "weight dtype": (lambda a: dict(weight=a["weight"].float()), "dtype"),
    "weight numel": (lambda a: dict(weight=a["weight"][:64]), "hidden"),
    "bias dtype": (lambda a: dict(bias=a["bias"].float()), "dtype"),
    "bias numel": (lambda a: dict(bias=a["bias"].repeat(2)), "hidden"),
    "eps zero": (lambda a: dict(eps=0.0), "eps"),
    "eps negative": (lambda a: dict(eps=-1e-6), "eps"),
    "eps not finite": (lambda a: dict(eps=float("inf")), "eps"),
}


@pytest.mark.parametrize("name", list(REJECTED))
def test_rejects_one_invalid_condition(name):
    override, match = REJECTED[name]
    args = valid_call()
    args.update(override(args))
    with pytest.raises((RuntimeError, ValueError), match=match):
        layernorm_scale_shift(**args)


@pytest.mark.parametrize("hidden", [8193, 16384])
def test_rejects_hidden_above_the_limit(hidden):
    scale = torch.randn(hidden, device="xpu", dtype=torch.bfloat16)
    with pytest.raises((RuntimeError, ValueError), match="hidden must be in"):
        layernorm_scale_shift(_wide(hidden), scale)


def test_rejects_zero_hidden():
    x = torch.empty(1, 2, 0, device="xpu", dtype=torch.bfloat16)
    with pytest.raises((RuntimeError, ValueError), match="hidden must be in"):
        layernorm_scale_shift(x, torch.empty(0, device="xpu", dtype=torch.bfloat16))
