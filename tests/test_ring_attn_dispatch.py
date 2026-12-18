"""CPU-only control-flow regressions; native attention/IPC are mocked."""

import importlib
from unittest.mock import call, Mock

import pytest
import torch

ring = importlib.import_module("deep_symm.ring_attn.ring_attn")
quant = importlib.import_module("deep_symm.ring_attn.quantization")


def test_public_api_only_exports_high_level_functions():
    package = importlib.import_module("deep_symm.ring_attn")
    expected = {
        "attn_fp8_mixed",
        "attn_mxfp4",
        "sage_v2",
        "ring_attn_fmha",
        "ring_attn_ipc_forward",
        "ring_attn_ipc_clear_cache",
        "ring_attn_ipc_transport_mode",
        # phhybrid is part of the public ring-attention API (exported by
        # deep_symm.ring_attn.__init__); this expectation predated it.
        "phhybrid",
        "phhybrid_ring_round",
        "sageattn_phhybrid",
    }
    assert set(package.__all__) == expected
    assert package.attn_mxfp8 is package.sage_v2
    public_callables = {name for name, value in vars(package).items() if not name.startswith("_") and callable(value)}
    assert public_callables == expected | {"attn_mxfp8"}
    namespace = {}
    exec("from deep_symm.ring_attn import *", namespace)
    assert set(namespace) - {"__builtins__"} == expected
    for name in (
        "MxQuantizationBackend",
        "MXFP4_QUANTIZATION",
        "MXFP4_HMT_QUANTIZATION",
        "MXFP8_QUANTIZATION",
        "FP8_MIXED_QUANTIZATION",
        "FP8_MIXED_HMT_QUANTIZATION",
        "Mxfp4Query",
        "Mxfp4KV",
        "Mxfp8Query",
        "Mxfp8KV",
        "Fp8MixedQuery",
        "Fp8MixedKV",
    ):
        assert not hasattr(package, name)
        assert hasattr(quant, name)
    for name in ("ring_attn_fmha_round", "ring_attn_fp8_round"):
        assert not hasattr(package, name)
        assert callable(getattr(ring, name))


@pytest.mark.parametrize("precision", ["mxfp4", "mxfp8", "fp8_mixed"])
def test_attention_compatibility_alias(precision):
    package = importlib.import_module("deep_symm.ring_attn")
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    round_name = "_sage_v2_round" if precision == "mxfp8" else f"_attn_{precision}_round"
    public_name = "sage_v2" if precision == "mxfp8" else f"attn_{precision}"
    attention = getattr(module, round_name)
    assert attention.__name__ == round_name
    assert not hasattr(package, round_name)
    if precision == "mxfp8":
        assert module.sage_v2_from_quantized is attention
        assert module.sage_v2_from_prepared is attention
        assert module.attn_mxfp8_from_quantized is attention
        assert module.attn_mxfp8_from_prepared is attention
        assert module.attn_mxfp8 is module.sage_v2
    else:
        assert getattr(module, f"attn_{precision}_from_quantized") is attention
        assert getattr(module, f"attn_{precision}_from_prepared") is attention
    assert getattr(package, public_name) is getattr(module, public_name)


@pytest.mark.parametrize("precision", ["mxfp4", "fp8_mixed"])
@pytest.mark.parametrize("return_lse", [True, False])
def test_unified_external_skips_quantization(monkeypatch, precision, return_lse):
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    q = torch.empty((1, 64, 1, 64), dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    query, kv = object(), object()
    adapter = Mock(return_value=(query, kv, ()))
    attention = Mock(return_value=object())
    quantize = Mock(side_effect=AssertionError("must not requantize"))
    monkeypatch.setattr(module, "prepared_mx_from_tensors", adapter)
    monkeypatch.setattr(module, f"_attn_{precision}_round", attention)
    monkeypatch.setattr(module, f"quantize_{precision}", quantize)
    monkeypatch.setattr(module, "_C", Mock(spec=[]))
    result = getattr(module, f"attn_{precision}")(
        q,
        q,
        q,
        "NHD",
        return_lse,
        q_scale=scale,
        k_scale=scale,
        v_scale=scale,
        valid_kv_len=61,
    )
    assert result is attention.return_value
    adapter.assert_called_once_with(precision, q, q, q, scale, scale, scale)
    attention.assert_called_once_with(query, kv, return_lse=return_lse, valid_kv_len=61)
    quantize.assert_not_called()


@pytest.mark.parametrize("precision", ["mxfp4", "fp8_mixed"])
@pytest.mark.parametrize("mask", [1, 2, 3, 4, 5, 6])
def test_unified_rejects_partial_scales(precision, mask):
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    scales = {name: object() for i, name in enumerate(("q_scale", "k_scale", "v_scale")) if mask & (1 << i)}
    with pytest.raises(ValueError, match="provided together"):
        getattr(module, f"attn_{precision}")(None, None, None, **scales)


@pytest.mark.parametrize("precision", ["mxfp4", "fp8_mixed"])
def test_unified_external_requires_nhd(precision):
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    with pytest.raises(ValueError, match="NHD"):
        getattr(module, f"attn_{precision}")(None, None, None, q_scale=object(), k_scale=object(), v_scale=object())


@pytest.mark.parametrize("precision", ["mxfp4", "fp8_mixed"])
@pytest.mark.parametrize("valid_kv_len", [None, 61])
@pytest.mark.parametrize("return_lse", [True, False])
def test_unified_bf16_dispatch(monkeypatch, precision, valid_kv_len, return_lse):
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    # Tensor metadata only: no GPU allocation or native execution in this test.
    q = Mock(device=torch.device("xpu:0"), dtype=torch.bfloat16, ndim=4, shape=(1, 64, 1, 128))
    strides = (8192, 128, 128, 1)
    q.stride.side_effect = lambda dim=None: strides if dim is None else strides[dim]
    q.data_ptr.return_value = 8
    output, lse = object(), object()
    monkeypatch.setattr(torch, "empty_like", Mock(return_value=output))
    monkeypatch.setattr(torch, "empty", Mock(return_value=lse))
    native = Mock()
    monkeypatch.setattr(module, "_C", native)
    query, kv = object(), object()
    quantize = Mock(return_value=(query, kv))
    attention = Mock(return_value=object())
    adapter = Mock(side_effect=AssertionError("BF16 must not use external adapter"))
    monkeypatch.setattr(module, f"quantize_{precision}", quantize)
    monkeypatch.setattr(module, f"_attn_{precision}_round", attention)
    monkeypatch.setattr(module, "prepared_mx_from_tensors", adapter)
    result = getattr(module, f"attn_{precision}")(q, q, q, "NHD", return_lse, valid_kv_len=valid_kv_len)
    if valid_kv_len is None:
        assert result == ((output, lse) if return_lse else output)
        getattr(native, f"attn_{precision}").assert_called_once_with(q, q, q, output, True, lse)
        quantize.assert_not_called()
        attention.assert_not_called()
    else:
        kwargs = {"tensor_layout": "NHD", "valid_kv_len": valid_kv_len}
        quantize.assert_called_once_with(q, q, q, **kwargs)
        attention.assert_called_once_with(query, kv, return_lse=return_lse, valid_kv_len=valid_kv_len)
        assert result is attention.return_value
        getattr(native, f"attn_{precision}").assert_not_called()
    adapter.assert_not_called()


@pytest.mark.parametrize("precision", ["mxfp4", "mxfp8", "fp8_mixed"])
@pytest.mark.parametrize("suffix", ["", "_into"])
def test_legacy_prepare_aliases(precision, suffix):
    package = importlib.import_module("deep_symm.ring_attn")
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    legacy_name = f"attn_{precision}_prepare{suffix}"
    canonical = getattr(quant, f"quantize_{precision}{suffix}")
    assert not hasattr(package, legacy_name)
    assert getattr(module, legacy_name) is canonical
    assert legacy_name not in package.__all__
    assert not hasattr(package, f"quantize_{precision}{suffix}")


@pytest.mark.parametrize("precision", ["fp8_mixed_hmt", "mxfp4_hmt"])
@pytest.mark.parametrize("into", [False, True])
def test_hmt_quantizer_accepts_valid_kv_len(monkeypatch, precision, into):
    q = torch.empty((1, 64, 1, 128), dtype=torch.bfloat16)
    native_outputs = tuple(torch.empty(1, dtype=torch.uint8) for _ in range(6))
    native_name = f"quantize_{precision}{'_into' if into else ''}"
    native = Mock(return_value=native_outputs)
    monkeypatch.setattr(quant._C, native_name, native, raising=False)

    args = (q, q, q, ()) if into else (q, q, q)
    query, kv = getattr(quant, native_name)(
        *args,
        tensor_layout="NHD",
        valid_kv_len=61,
    )

    expected_args = (q, q, q, [], True, 61) if into else (q, q, q, True, 61)
    native.assert_called_once_with(*expected_args)
    assert query.seq_len == kv.seq_len == 64


@pytest.mark.parametrize("precision", ["mxfp4", "mxfp4_hmt", "fp8_mixed", "fp8_mixed_hmt"])
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("ce_write", [False, True])
def test_ring_quantizes_once_and_reuses_query(monkeypatch, precision, external, world, ce_write):
    """Producer selection must not introduce staging copies or per-round quantization."""
    rank = 1 if world > 1 else 0
    lengths = [61] if world == 1 else [64, 61] + [0] * (world - 2)
    data = torch.empty(4096, dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    query_type = quant.Mxfp4Query if precision.startswith("mxfp4") else quant.Fp8MixedQuery
    kv_type = quant.Mxfp4KV if precision.startswith("mxfp4") else quant.Fp8MixedKV
    query = query_type(data, scale, 1, 64, "NHD")
    kv = kv_type(data, data, scale, scale, 1, 64, "NHD")
    payloads = (kv.key, kv.value, kv.key_scale, kv.value_scale)
    backend = Mock(name="producer")
    backend.name, backend.precision = "test", precision
    backend.quantize.return_value = query, kv
    backend.quantize_into.return_value = query, kv
    default_backend = Mock(return_value=backend)
    adapter = Mock(return_value=(query, kv, payloads))
    monkeypatch.setattr(quant, "default_mx_quantization_backend", default_backend)
    monkeypatch.setattr(quant, "prepared_mx_from_tensors", adapter)
    monkeypatch.setattr(ring, "_require_symbol", Mock())
    monkeypatch.setattr(ring.dist, "is_available", lambda: True)
    monkeypatch.setattr(ring.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ring, "_world_size", lambda pg: world)
    monkeypatch.setattr(ring, "_rank", lambda pg: rank)
    cache = Mock(
        rank=rank, next_rank=0, prev_rank=0, ce_write=ce_write, num_buffers=max(1, world - 1), staging_slot=world - 1
    )
    cache.acquire_pass.return_value = cache.begin_pass.return_value = 0
    cache.slot_payloads.return_value = payloads
    cache.source_slot.side_effect = lambda base, step: cache.staging_slot if step == 0 else step - 1
    cache.push_payloads.return_value = cache.pull_payloads.return_value = []
    by_specs = Mock(return_value=cache)
    by_payloads = Mock(return_value=cache)
    monkeypatch.setattr(ring, "_get_payload_cache_for_specs", by_specs)
    monkeypatch.setattr(ring, "_get_payload_cache", by_payloads)
    output, lse = object(), object()
    attention = Mock(return_value=(output, lse))
    consumer = "mxfp4" if precision.startswith("mxfp4") else "fp8_mixed"
    module = importlib.import_module(f"deep_symm.ring_attn.{consumer}")
    monkeypatch.setattr(module, f"_attn_{consumer}_round", attention)
    stream, producer_done = Mock(), Mock()
    current_stream = Mock(return_value=stream)
    event = Mock(return_value=producer_done)
    monkeypatch.setattr(torch.xpu, "current_stream", current_stream)
    monkeypatch.setattr(torch.xpu, "Event", event)
    trace = Mock()
    trace.attach_mock(backend.quantize_into, "quantize_into")
    trace.attach_mock(producer_done.record, "record_producer")
    trace.attach_mock(attention, "attention")
    trace.attach_mock(cache.record_local_consumer, "record_consumer")
    trace.attach_mock(producer_done.synchronize, "wait_producer")
    trace.attach_mock(cache.push_payloads, "push")
    trace.attach_mock(cache.publish_source, "publish_source")
    trace.attach_mock(cache.pull_payloads, "pull")

    scales = {}
    if external:
        q = data.view(1, 64, 1, 64)
        scales = {"q_scale": scale, "k_scale": scale, "v_scale": scale}
    else:
        q = Mock(device=torch.device("xpu:0"), dtype=torch.bfloat16, ndim=4, shape=(1, 64, 1, 128), requires_grad=False)
        q.is_contiguous.return_value = True
    result = ring.ring_attn_ipc_forward(
        None,
        q,
        q,
        q,
        precision=precision,
        valid_kv_lens=lengths,
        return_softmax_lse=False,
        **scales,
    )
    # For world=1 the mocked consumer returns its tuple unchanged.
    assert result is (attention.return_value if world == 1 else output)
    assert attention.call_count == sum(length > 0 for length in lengths)
    assert all(attention_call.args[0] is query for attention_call in attention.call_args_list)
    if world > 1:
        assert attention.call_args_list[0].kwargs["return_lse"] is True
        for attention_call in attention.call_args_list[1:]:
            assert attention_call.kwargs["merge_out"] is output
            assert attention_call.kwargs["merge_lse"] is lse
    kwargs = {"tensor_layout": "NHD", "valid_kv_len": lengths[rank]}
    if external:
        adapter.assert_called_once()
        default_backend.assert_not_called()
        backend.quantize.assert_not_called()
        backend.quantize_into.assert_not_called()
    else:
        adapter.assert_not_called()
        default_backend.assert_called_once_with(precision)
        if world == 1:
            backend.quantize.assert_called_once_with(q, q, q, **kwargs)
            backend.quantize_into.assert_not_called()
        else:
            backend.quantize.assert_not_called()
            backend.quantize_into.assert_called_once_with(q, q, q, payloads, **kwargs)
            cache.acquire_pass.assert_called_once()
            cache.producer_ready.assert_not_called()
            cache.begin_pass.assert_not_called()  # No extra local staging copy.
            event.assert_called_once_with()
            current_stream.assert_called_once_with(cache.device)
            producer_done.record.assert_called_once_with(stream)
            producer_done.synchronize.assert_called_once_with()
            stream.synchronize.assert_not_called()
            first_hop = (
                [call.push(cache.staging_slot, payloads, 0)]
                if ce_write
                else [call.publish_source(cache.staging_slot, 1), call.pull(cache.staging_slot, 0)]
            )
            assert trace.mock_calls[: 5 + len(first_hop)] == [
                call.quantize_into(q, q, q, payloads, **kwargs),
                call.record_producer(stream),
                call.attention(*attention.call_args_list[0].args, **attention.call_args_list[0].kwargs),
                call.record_consumer(cache.staging_slot),
                call.wait_producer(),
                *first_hop,
            ]
            cache.end_pass.assert_called_once_with(False)
    if world == 1:
        by_specs.assert_not_called()
        by_payloads.assert_not_called()
    elif external:
        by_specs.assert_not_called()
        by_payloads.assert_called_once()
    else:
        by_specs.assert_called_once()
        by_payloads.assert_not_called()


@pytest.mark.parametrize("precision", ["mxfp4", "fp8_mixed"])
@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("ce_write", [True, False])
@pytest.mark.parametrize("round_fails", [False, True])
def test_external_payload_acquires_one_cache(monkeypatch, precision, reuse, ce_write, round_fails):
    q = torch.empty((1, 64, 1, 64), dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    query_type = quant.Mxfp4Query if precision == "mxfp4" else quant.Fp8MixedQuery
    kv_type = quant.Mxfp4KV if precision == "mxfp4" else quant.Fp8MixedKV
    prepared_q = query_type(q.flatten(), scale, 1, 64, "NHD")
    kv = kv_type(q.flatten(), q.flatten(), scale, scale, 1, 64, "NHD")
    payloads = (kv.key, kv.value, kv.key_scale, kv.value_scale)
    monkeypatch.setattr(quant, "prepared_mx_from_tensors", Mock(return_value=(prepared_q, kv, payloads)))
    monkeypatch.setattr(ring, "_require_symbol", Mock())
    monkeypatch.setattr(ring.dist, "is_available", lambda: True)
    monkeypatch.setattr(ring.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ring, "_world_size", lambda pg: 2)
    cache = Mock(rank=0, next_rank=1, prev_rank=1, num_buffers=1, ce_write=ce_write)
    cache.acquire_pass.return_value = 0
    cache.begin_pass.return_value = 0
    cache.source_slot.return_value = 0
    cache.slot_payloads.return_value = payloads
    cache.push_payloads.return_value = [1]
    cache.pull_payloads.return_value = [1]
    factory = Mock(return_value=cache)
    monkeypatch.setattr(ring, "_get_payload_cache", factory)
    close = Mock()
    monkeypatch.setattr(ring, "_close_payload_caches", close)
    stream = Mock()
    monkeypatch.setattr(torch.xpu, "current_stream", Mock(return_value=stream))
    output = torch.empty((1, 64, 1, 128), dtype=torch.bfloat16)
    lse = torch.empty((1, 1, 64))
    attention = Mock(return_value=(output, lse))
    error = RuntimeError("attention round failed")
    if round_fails:
        attention.side_effect = error
    module = importlib.import_module(f"deep_symm.ring_attn.{precision}")
    monkeypatch.setattr(module, f"_attn_{precision}_round", attention)
    cleanup = Mock()
    cleanup.attach_mock(cache.wait, "wait")
    cleanup.attach_mock(cache.end_pass, "end_pass")
    cleanup.attach_mock(stream.synchronize, "synchronize")
    cleanup.attach_mock(close, "close")

    def forward():
        return ring.ring_attn_ipc_forward(
            None,
            q,
            q,
            q,
            precision=precision,
            q_scale=scale,
            k_scale=scale,
            v_scale=scale,
            reuse_ipc_cache=reuse,
            return_softmax_lse=False,
        )

    if round_fails:
        with pytest.raises(RuntimeError, match="attention round failed") as failure:
            forward()
        assert failure.value is error
    else:
        assert forward() is output

    factory.assert_called_once_with(
        None,
        payloads,
        (precision, "external", 1, 64, "NHD", None, None, None),
        reuse_cache=reuse,
    )
    assert attention.call_count == (1 if round_fails else 2)
    if ce_write:
        cache.acquire_pass.assert_called_once()
        cache.producer_ready.assert_called_once()
        cache.begin_pass.assert_not_called()
        cache.push_payloads.assert_called_once_with(None, payloads, 0)
    else:
        cache.begin_pass.assert_called_once_with(payloads)
        cache.acquire_pass.assert_not_called()
        cache.pull_payloads.assert_called_once_with(0, 0)
    if round_fails:
        assert cleanup.mock_calls == [call.wait([1]), call.end_pass(True)]
    else:
        expected = [call.wait([1]), call.wait([]), call.end_pass(False)]
        if not reuse:
            expected.extend([call.synchronize(), call.close((cache,))])
        assert cleanup.mock_calls == expected


def test_mxfp8_external_mean_contract(monkeypatch):
    q = torch.empty((1, 64, 1, 128), dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    payloads = (q, q, q, q, q)
    monkeypatch.setattr(quant, "validate_prepared_mx", Mock(return_value=payloads))

    with pytest.raises(ValueError, match="value_mean"):
        quant.prepared_mx_from_tensors("mxfp8", q, q, q, scale, scale, scale, smooth_v=True)

    query, kv, adapted = quant.prepared_mx_from_tensors("mxfp8", q, q, q, scale, scale, scale, smooth_v=False)
    assert adapted is payloads
    assert query.heads == kv.heads == 1
    assert kv.value_mean is not None
    assert kv.value_mean.shape == (1, 1, 128)
    assert kv.value_mean.dtype == torch.float32
    assert not kv.value_mean.any()


def test_mxfp8_rejects_missing_external_mean_in_both_entry_points(monkeypatch):
    q = torch.empty((1, 64, 1, 128), dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    module = importlib.import_module("deep_symm.ring_attn.mxfp8")
    with pytest.raises(ValueError, match="value_mean"):
        module.sage_v2(
            q,
            q,
            q,
            tensor_layout="NHD",
            q_scale=scale,
            k_scale=scale,
            v_scale=scale,
            smooth_v=True,
        )

    monkeypatch.setattr(ring, "_require_symbol", Mock())
    with pytest.raises(ValueError, match="value_mean"):
        ring.ring_attn_ipc_forward(
            None,
            q,
            q,
            q,
            precision="mxfp8",
            q_scale=scale,
            k_scale=scale,
            v_scale=scale,
            smooth_v=True,
        )


def test_mxfp8_kv_specs_include_v_mean_and_padding():
    q = torch.empty((1, 65, 2, 128))
    specs = quant.mxfp8_kv_specs(q, "NHD")
    elements = 2 * 128 * 128
    assert specs == (
        ((elements,), torch.uint8),
        ((elements,), torch.uint8),
        ((elements // 32,), torch.uint8),
        ((elements // 32,), torch.uint8),
        ((1, 2, 128), torch.float32),
    )


def test_mxfp8_ring_rejects_missing_remote_mean_payload(monkeypatch):
    rank = 1
    q = Mock(
        device=torch.device("xpu:0"),
        dtype=torch.bfloat16,
        ndim=4,
        shape=(1, 64, 1, 128),
        requires_grad=False,
    )
    q.is_contiguous.return_value = True
    data = torch.empty(256, dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    value_mean = torch.empty((1, 1, 128), dtype=torch.float32)
    query = quant.Mxfp8Query(data, scale, 1, 64, "NHD")
    kv = quant.Mxfp8KV(data, data, scale, scale, 1, 64, "NHD", value_mean)
    payloads = (kv.key, kv.value, kv.key_scale, kv.value_scale)
    backend = Mock(name="producer")
    backend.name, backend.precision = "test-mxfp8", "mxfp8"
    backend.quantize.return_value = query, kv
    backend.quantize_into.return_value = query, kv
    backend.kv_specs.return_value = ((payloads[0].shape, torch.uint8),)
    monkeypatch.setattr(quant, "default_mx_quantization_backend", Mock(return_value=backend))
    monkeypatch.setattr(ring, "_require_symbol", Mock())
    monkeypatch.setattr(ring.dist, "is_available", lambda: True)
    monkeypatch.setattr(ring.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ring, "_world_size", lambda pg: 2)
    monkeypatch.setattr(ring, "_rank", lambda pg: rank)
    cache = Mock(
        rank=rank,
        next_rank=0,
        prev_rank=0,
        ce_write=False,
        num_buffers=1,
        staging_slot=1,
    )
    cache.acquire_pass.return_value = 7
    cache.slot_payloads.return_value = payloads
    cache.source_slot.return_value = 0
    cache.push_payloads.return_value = []
    cache.pull_payloads.return_value = []
    monkeypatch.setattr(ring, "_get_payload_cache_for_specs", Mock(return_value=cache))

    with pytest.raises(ValueError, match="missing the V mean payload"):
        ring.ring_attn_ipc_forward(
            None,
            q,
            q,
            q,
            precision="mxfp8",
            valid_kv_lens=[64, 61],
            return_softmax_lse=False,
            smooth_v=True,
            qk_rotation="rh128",
            rotation_seed=7,
        )
    cache.end_pass.assert_called_once_with(True)


def test_mxfp8_rotation_resolution_and_seed_are_deterministic():
    cpu = torch.device("cpu")
    signs42, mask42 = quant._mxfp8_rotation_tensors(cpu, 128, "rh128", 42)
    signs42_again, mask42_again = quant._mxfp8_rotation_tensors(cpu, 128, "auto", 42)
    signs43, mask43 = quant._mxfp8_rotation_tensors(cpu, 128, "rh128", 43)
    assert torch.equal(signs42, signs42_again)
    assert torch.equal(mask42, mask42_again)
    assert not torch.equal(signs42, signs43)
    assert not torch.equal(mask42, mask43)
    assert signs42.dtype == torch.float32
    assert mask42.dtype == torch.int32
    assert quant.resolve_qk_rotation("auto", 128) is True
    assert quant.resolve_qk_rotation("auto", 64) is False
    assert quant.resolve_qk_rotation(None, 128) is False
    empty_signs, empty_mask = quant._mxfp8_rotation_tensors(cpu, 128, None, 42)
    assert empty_signs.numel() == 0
    assert empty_mask.numel() == 0


def test_mxfp8_ring_passes_mean_payload_and_rotation_metadata(monkeypatch):
    rank = 1
    lengths = [64, 61]
    q = Mock(
        device=torch.device("xpu:0"),
        dtype=torch.bfloat16,
        ndim=4,
        shape=(1, 64, 1, 128),
        requires_grad=False,
    )
    q.is_contiguous.return_value = True
    data = torch.empty(256, dtype=torch.uint8)
    scale = torch.empty(256, dtype=torch.uint8)
    value_mean = torch.empty((1, 1, 128), dtype=torch.float32)
    query = quant.Mxfp8Query(data, scale, 1, 64, "NHD")
    kv = quant.Mxfp8KV(data, data, scale, scale, 1, 64, "NHD", value_mean)
    payloads = (kv.key, kv.value, kv.key_scale, kv.value_scale, kv.value_mean)
    backend = Mock(name="producer")
    backend.name, backend.precision = "test-mxfp8", "mxfp8"
    backend.quantize.return_value = query, kv
    backend.quantize_into.return_value = query, kv
    backend.kv_specs.return_value = ((payloads[0].shape, torch.uint8),)
    default_backend = Mock(return_value=backend)
    monkeypatch.setattr(quant, "default_mx_quantization_backend", default_backend)
    monkeypatch.setattr(ring, "_require_symbol", Mock())
    monkeypatch.setattr(ring.dist, "is_available", lambda: True)
    monkeypatch.setattr(ring.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ring, "_world_size", lambda pg: 2)
    monkeypatch.setattr(ring, "_rank", lambda pg: rank)
    cache = Mock(
        rank=rank,
        next_rank=0,
        prev_rank=0,
        ce_write=False,
        num_buffers=1,
        staging_slot=1,
    )
    cache.acquire_pass.return_value = 7
    cache.slot_payloads.return_value = payloads
    cache.source_slot.return_value = 0
    cache.push_payloads.return_value = []
    cache.pull_payloads.return_value = []
    by_specs = Mock(return_value=cache)
    monkeypatch.setattr(ring, "_get_payload_cache_for_specs", by_specs)
    output = object()
    lse = object()
    attention = Mock(return_value=(output, lse))
    module = importlib.import_module("deep_symm.ring_attn.mxfp8")
    monkeypatch.setattr(module, "_sage_v2_round", attention)

    result = ring.ring_attn_ipc_forward(
        None,
        q,
        q,
        q,
        precision="mxfp8",
        valid_kv_lens=lengths,
        return_softmax_lse=False,
        smooth_v=True,
        qk_rotation="rh128",
        rotation_seed=7,
    )

    assert result is output
    default_backend.assert_called_once_with("mxfp8")
    by_specs.assert_called_once_with(
        None,
        backend.kv_specs.return_value,
        q.device,
        ("mxfp8", "test-mxfp8", 1, 64, "NHD", True, True, 7),
        reuse_cache=True,
    )
    backend.quantize.assert_not_called()
    backend.quantize_into.assert_called_once_with(
        q,
        q,
        q,
        payloads,
        tensor_layout="NHD",
        valid_kv_len=61,
        smooth_v=True,
        qk_rotation="rh128",
        rotation_seed=7,
    )
    assert attention.call_count == 2
    first_kv = attention.call_args_list[0].args[1]
    assert first_kv.value_mean is value_mean
    assert attention.call_args_list[0].kwargs == {
        "return_lse": True,
        "valid_kv_len": 61,
        "smooth_v": True,
    }
    assert attention.call_args_list[1].kwargs == {
        "merge_out": output,
        "merge_lse": lse,
        "valid_kv_len": None,
        "smooth_v": True,
    }
    cache.end_pass.assert_called_once_with(False)
