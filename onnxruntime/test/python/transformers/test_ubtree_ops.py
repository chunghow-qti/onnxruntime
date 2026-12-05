# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806

"""Unit tests for irregular-tree speculative verification (tree_parent_ids) in
PagedAttention, VarlenCausalConvWithState, and GatedDeltaNet on CUDA.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx

TensorProto = onnx.TensorProto
helper = onnx.helper


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / norm


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _load_ort_with_cuda_plugin():
    """Import onnxruntime (preferring ORT_BUILD_DIR when set) and ensure CUDA EP is available."""
    ort_bld = os.environ.get("ORT_BUILD_DIR", "")
    if ort_bld and os.path.isdir(ort_bld):
        cuda_root = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4")
        cudnn_root = os.environ.get("CUDNN_HOME", r"C:\cuDNN\9.27.0.42_cuda13")
        candidate_dirs = [
            ort_bld,
            os.path.join(cuda_root, "bin", "arm64"),
            os.path.join(cuda_root, "bin", "x64"),
            os.path.join(cuda_root, "bin"),
            os.path.join(cudnn_root, "bin", "arm64"),
            os.path.join(cudnn_root, "bin", "x64"),
            os.path.join(cudnn_root, "bin"),
            r"C:\cudnn-windows-arm64-9.27.0.42_cuda13\bin\arm64",
            r"C:\cudnn-windows-arm64-9.27.0.42_cuda13\bin",
        ]
        for d in candidate_dirs:
            if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
        core_dll = Path(ort_bld) / "onnxruntime.dll"
        if core_dll.is_file():
            ctypes.WinDLL(str(core_dll))
    import onnxruntime as ort  # noqa: PLC0415

    plugin_path = os.environ.get("ORT_CUDA_PLUGIN_PATH", "")
    if plugin_path and os.path.isfile(plugin_path):
        if not any(d.ep_name == "CUDAExecutionProvider" for d in ort.get_ep_devices()):
            ort.register_execution_provider_library("CUDAExecutionProvider", plugin_path)
    return ort


def _make_cpu_session(ort, model_proto: onnx.ModelProto):
    so = ort.SessionOptions()
    return ort.InferenceSession(model_proto.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])


def _make_cuda_session(ort, model_proto: onnx.ModelProto):
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    ep_devs = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
    if ep_devs:
        so.add_provider_for_devices([ep_devs[0]], {})
        return ort.InferenceSession(model_proto.SerializeToString(), sess_options=so)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return ort.InferenceSession(
            model_proto.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
        )
    return None


def _ancestors(parents: list[int], u: int) -> list[int]:
    chain = []
    cur = u
    while 0 <= cur < len(parents):
        chain.append(cur)
        nxt = parents[cur]
        cur = nxt if nxt < cur else -1
    chain.reverse()
    return chain


class TestUBTreeCudaOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ort = _load_ort_with_cuda_plugin()
        except Exception as exc:
            raise unittest.SkipTest(f"onnxruntime unavailable: {exc}") from exc

    def test_varlen_causal_conv_tree_parent_ids(self):
        # Branching tree of W=12 nodes across B=2 sequences, kernel_size=4 (pad=3), capacity=16
        B, W, C, K, cap = 2, 12, 64, 4, 16
        parents_seq = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10]
        tree_parents = np.array(parents_seq * B, dtype=np.int32)
        cu_seqlens = np.array([0, W, 2 * W], dtype=np.int32)
        cap_cnt = np.array([W, W], dtype=np.int32)

        rng = np.random.default_rng(7)
        x = rng.standard_normal((B * W, C)).astype(np.float16)
        w = (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16)
        bias = (rng.standard_normal((C,)) * 0.1).astype(np.float16)
        init_state = rng.standard_normal((B, C, K - 1)).astype(np.float16)

        ref_out = np.empty_like(x)
        for b in range(B):
            for u in range(W):
                anc = _ancestors(parents_seq, u)
                taps = []
                need_state = K - len(anc)
                if need_state > 0:
                    for s_idx in range(K - 1 - need_state, K - 1):
                        taps.append(init_state[b, :, s_idx].astype(np.float32))
                for node in anc[-K:]:
                    taps.append(x[b * W + node].astype(np.float32))
                taps_t = np.stack(taps, axis=-1)  # [C, K]
                val = (taps_t * w[:, 0, :].astype(np.float32)).sum(axis=-1) + bias.astype(np.float32)
                val = val * _sigmoid(val)
                ref_out[b * W + u] = val.astype(np.float16)

        node = helper.make_node(
            "VarlenCausalConvWithState",
            ["x", "w", "cu", "b", "init", "cap_cnt", "", "", "", "", "", "", "", "parents"],
            ["y", "final_state", "su"],
            domain="com.microsoft",
            activation="silu",
            state_update_capacity=cap,
        )
        g = helper.make_graph(
            [node],
            "conv_tree",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT16, [B * W, C]),
                helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [B + 1]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                helper.make_tensor_value_info("init", TensorProto.FLOAT16, [B, C, K - 1]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [B]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [B * W]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT16, [B * W, C]),
                helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [B, C, K - 1]),
                helper.make_tensor_value_info("su", TensorProto.FLOAT16, [B, cap, C]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        feeds = {
            "x": x,
            "w": w,
            "cu": cu_seqlens,
            "b": bias,
            "init": init_state,
            "cap_cnt": cap_cnt,
            "parents": tree_parents,
        }
        cpu_sess = _make_cpu_session(self.ort, m)
        y_cpu, fs_cpu, su_cpu = cpu_sess.run(None, feeds)
        np.testing.assert_allclose(y_cpu, ref_out, rtol=2e-3, atol=2e-3)
        np.testing.assert_array_equal(su_cpu[0, :W], x[:W])

        sess = _make_cuda_session(self.ort, m)
        if sess is not None:
            y_np, fs_np, su_np = sess.run(None, feeds)
            np.testing.assert_allclose(y_np, ref_out, rtol=2e-3, atol=2e-3)
            np.testing.assert_allclose(fs_np, fs_cpu, rtol=2e-3, atol=2e-3)
            np.testing.assert_array_equal(su_np[0, :W], x[:W])

            # Mixed ragged batch: 12-node tree + 96-token linear (-2) row exceeds 2 * (32 + 16) and must not split.
            lin_len = 96
            tot_mix = W + lin_len
            x_mix = rng.standard_normal((tot_mix, C)).astype(np.float16)
            p_mix = np.array(parents_seq + [-2] * lin_len, dtype=np.int32)
            cu_mix = np.array([0, W, tot_mix], dtype=np.int32)
            cap_mix = np.array([W, 0], dtype=np.int32)
            g_mix = helper.make_graph(
                [node],
                "conv_tree_mix",
                [
                    helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["T", C]),
                    helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                    helper.make_tensor_value_info("cu", TensorProto.INT32, [3]),
                    helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                    helper.make_tensor_value_info("init", TensorProto.FLOAT16, [2, C, K - 1]),
                    helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [2]),
                    helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]),
                ],
                [
                    helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["T", C]),
                    helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [2, C, K - 1]),
                    helper.make_tensor_value_info("su", TensorProto.FLOAT16, [2, cap, C]),
                ],
            )
            m_mix = helper.make_model(
                g_mix, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )
            feeds_mix = {
                "x": x_mix,
                "w": w,
                "cu": cu_mix,
                "b": bias,
                "init": init_state,
                "cap_cnt": cap_mix,
                "parents": p_mix,
            }
            y_mix_cpu, fs_mix_cpu, _ = _make_cpu_session(self.ort, m_mix).run(None, feeds_mix)
            y_mix_cuda, fs_mix_cuda, _ = _make_cuda_session(self.ort, m_mix).run(None, feeds_mix)
            np.testing.assert_allclose(y_mix_cuda, y_mix_cpu, rtol=2e-3, atol=2e-3)
            np.testing.assert_allclose(fs_mix_cuda, fs_mix_cpu, rtol=2e-3, atol=2e-3)

    def test_gated_delta_net_tree_parent_ids_staged_and_generic(self):
        # W=32 branching tree exercises slot 31 as well as both QwenStaged (16,16,48,128,128) and generic (4,4,8,64,64).
        parents_seq = [
            -1,
            0,
            1,
            2,
            0,
            4,
            5,
            1,
            7,
            8,
            4,
            10,
            2,
            12,
            0,
            14,
            15,
            3,
            17,
            6,
            19,
            9,
            21,
            11,
            23,
            13,
            25,
            16,
            27,
            28,
            14,
            30,
        ]
        W = len(parents_seq)
        self.assertEqual(W, 32)
        cap = 32
        for hq, hk, hv, dk, dv in [(16, 16, 48, 128, 128), (4, 4, 8, 64, 64)]:
            for su_act_val in (1, 2):
                with self.subTest(hv=hv, dk=dk, su_act=su_act_val):
                    rng = np.random.default_rng(11)
                    q = rng.standard_normal((W, hq, dk)).astype(np.float16)
                    k = rng.standard_normal((W, hk, dk)).astype(np.float16)
                    v = rng.standard_normal((W, hv, dv)).astype(np.float16)
                    decay_raw = rng.standard_normal((W, hv)).astype(np.float16)
                    beta_raw = rng.standard_normal((W, hv)).astype(np.float16)
                    s0 = (rng.standard_normal((1, hv, dv, dk)) * 0.1).astype(np.float32)
                    a_log = np.zeros((hv,), dtype=np.float32)
                    dt_bias = np.zeros((hv,), dtype=np.float32)
                    scale = 1.0 / math.sqrt(dk)

                    # Build 2 pending transitions to fold into s0 before tree verification.
                    su_width = cap * (hv + hk * dk + hv * dv)
                    pending = np.zeros((1, su_width), dtype=np.float32)
                    p_dec = rng.uniform(0.7, 0.95, (2, hv)).astype(np.float32)
                    p_key = (rng.standard_normal((2, hk, dk)) * 0.1).astype(np.float32)
                    p_del = (rng.standard_normal((2, hv, dv)) * 0.1).astype(np.float32)
                    pending[0, : 2 * hv] = p_dec.reshape(-1)
                    key_off = cap * hv
                    del_off = key_off + cap * hk * dk
                    pending[0, key_off : key_off + 2 * hk * dk] = p_key.reshape(-1)
                    pending[0, del_off : del_off + 2 * hv * dv] = p_del.reshape(-1)

                    s0_folded = s0[0].copy()
                    for pt in range(2):
                        for h in range(hv):
                            kh_i = h * hk // hv
                            s0_folded[h] = s0_folded[h] * p_dec[pt, h] + np.outer(p_del[pt, h], p_key[pt, kh_i])

                    states = {-1: s0_folded.copy()}
                    ref_out = np.empty_like(v)
                    for u in range(W):
                        p_state = states[parents_seq[u]].copy()
                        qu = _l2_normalize(q[u].astype(np.float32), eps=1e-12)
                        ku = _l2_normalize(k[u].astype(np.float32), eps=1e-12)
                        g_u = np.exp(-np.exp(a_log) * _softplus(decay_raw[u].astype(np.float32) + dt_bias))
                        b_u = _sigmoid(beta_raw[u].astype(np.float32))
                        next_s = np.empty_like(p_state)
                        for h in range(hv):
                            kh_i = h * hk // hv
                            qh_i = h * hq // hv
                            sh = p_state[h] * g_u[h]
                            pred = sh @ ku[kh_i]
                            delta = b_u[h] * (v[u, h].astype(np.float32) - pred)
                            sh = sh + np.outer(delta, ku[kh_i])
                            next_s[h] = sh
                            ref_out[u, h] = (sh @ qu[qh_i] * scale).astype(np.float16)
                        states[u] = next_s

                    node = helper.make_node(
                        "GatedDeltaNet",
                        [
                            "q",
                            "k",
                            "v",
                            "cu",
                            "decay",
                            "beta",
                            "s0",
                            "a_log",
                            "dt_bias",
                            "cap_cnt",
                            "su_act",
                            "pending",
                            "pending_cnt",
                            "parents",
                        ],
                        ["out", "s_final", "su"],
                        domain="com.microsoft",
                        gate_activation="softplus",
                        beta_activation="sigmoid",
                        update_rule="gated_delta",
                        qk_l2_norm=1,
                        scale=scale,
                        state_update_capacity=cap,
                    )
                    g = helper.make_graph(
                        [node],
                        "gdn_tree",
                        [
                            helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, hq, dk]),
                            helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, hk, dk]),
                            helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, hv, dv]),
                            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                            helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [W, hv]),
                            helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [W, hv]),
                            helper.make_tensor_value_info("s0", TensorProto.FLOAT, [1, hv, dv, dk]),
                            helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                            helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                            helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [1]),
                            helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
                            helper.make_tensor_value_info("pending", TensorProto.FLOAT, [1, su_width]),
                            helper.make_tensor_value_info("pending_cnt", TensorProto.INT32, [1]),
                            helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
                        ],
                        [
                            helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, hv, dv]),
                            helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [1, hv, dv, dk]),
                            helper.make_tensor_value_info("su", TensorProto.FLOAT, [1, su_width]),
                        ],
                    )
                    m = helper.make_model(
                        g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                    )
                    # cap_cnt = [W - 1] (31) commits post-token final_state (states[31]); cap_cnt = [W] (32) keeps s0_folded!
                    for cap_n, want_final in ((W - 1, states[W - 1]), (W, s0_folded)):
                        feeds = {
                            "q": q,
                            "k": k,
                            "v": v,
                            "cu": np.array([0, W], dtype=np.int32),
                            "decay": decay_raw,
                            "beta": beta_raw,
                            "s0": s0,
                            "a_log": a_log,
                            "dt_bias": dt_bias,
                            "cap_cnt": np.array([cap_n], dtype=np.int32),
                            "su_act": np.array([su_act_val], dtype=np.int32),
                            "pending": pending,
                            "pending_cnt": np.array([2], dtype=np.int32),
                            "parents": np.array(parents_seq, dtype=np.int32),
                        }
                        sessions = [("CPU", _make_cpu_session(self.ort, m))]
                        cuda_sess = _make_cuda_session(self.ort, m)
                        if cuda_sess is not None:
                            sessions.append(("CUDA", cuda_sess))
                        for ep_label, s_run in sessions:
                            out_np, s_final_np, su_np = s_run.run(None, feeds)
                            np.testing.assert_allclose(out_np, ref_out, rtol=2e-3, atol=2e-3, err_msg=ep_label)
                            np.testing.assert_allclose(
                                s_final_np[0], want_final, rtol=1e-3, atol=1e-3, err_msg=ep_label
                            )
                            if cap_n == W:
                                # Replay captured factors along chains ending at slot 29 and slot 31!
                                dec_cap = su_np[0, : cap * hv].reshape(cap, hv)
                                key_cap = su_np[0, key_off : key_off + cap * hk * dk].reshape(cap, hk, dk)
                                del_cap = su_np[0, del_off : del_off + cap * hv * dv].reshape(cap, hv, dv)
                                for leaf in (29, 31):
                                    replayed = s0_folded.copy()
                                    for node_idx in _ancestors(parents_seq, leaf):
                                        for h in range(hv):
                                            kh_i = h * hk // hv
                                            replayed[h] = replayed[h] * dec_cap[node_idx, h] + np.outer(
                                                del_cap[node_idx, h], key_cap[node_idx, kh_i]
                                            )
                                    np.testing.assert_allclose(
                                        replayed, states[leaf], rtol=1e-3, atol=1e-3, err_msg=f"{ep_label} leaf={leaf}"
                                    )

        # Ragged edge cases on QwenStaged geometry: empty row [0, 0, 12] and mixed [12-node tree, 40-token linear (-2)].
        hq, hk, hv, dk, dv = 16, 16, 48, 128, 128
        scale = 1.0 / math.sqrt(dk)
        node_rag = helper.make_node(
            "GatedDeltaNet",
            ["q", "k", "v", "cu", "decay", "beta", "s0", "a_log", "dt_bias", "cap_cnt", "su_act", "", "", "parents"],
            ["out", "s_final", "su"],
            domain="com.microsoft",
            gate_activation="softplus",
            beta_activation="sigmoid",
            update_rule="gated_delta",
            qk_l2_norm=1,
            scale=scale,
            state_update_capacity=cap,
        )
        su_w = cap * (hv + hk * dk + hv * dv)
        g_rag = helper.make_graph(
            [node_rag],
            "gdn_ragged",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, ["T", hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["T", hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["T", hv, dv]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, ["T", hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, ["T", hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, ["T", hv, dv]),
                helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("su", TensorProto.FLOAT, [2, su_w]),
            ],
        )
        m_rag = helper.make_model(
            g_rag, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        cpu_rag = _make_cpu_session(self.ort, m_rag)
        cuda_rag = _make_cuda_session(self.ort, m_rag)
        if cuda_rag is not None:
            rng = np.random.default_rng(91)
            tree12 = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10]
            for cu_arr, par_list in (
                (np.array([0, 0, 12], dtype=np.int32), tree12),
                (np.array([0, 12, 52], dtype=np.int32), tree12 + [-2] * 40),
            ):
                tot = int(cu_arr[-1])
                feeds_rag = {
                    "q": rng.standard_normal((tot, hq, dk)).astype(np.float16),
                    "k": rng.standard_normal((tot, hk, dk)).astype(np.float16),
                    "v": rng.standard_normal((tot, hv, dv)).astype(np.float16),
                    "cu": cu_arr,
                    "decay": rng.standard_normal((tot, hv)).astype(np.float16),
                    "beta": rng.standard_normal((tot, hv)).astype(np.float16),
                    "s0": (rng.standard_normal((2, hv, dv, dk)) * 0.1).astype(np.float32),
                    "a_log": np.zeros((hv,), dtype=np.float32),
                    "dt_bias": np.zeros((hv,), dtype=np.float32),
                    "cap_cnt": np.array([0, 4], dtype=np.int32),
                    "su_act": np.array([1], dtype=np.int32),
                    "parents": np.array(par_list, dtype=np.int32),
                }
                o_cpu, sf_cpu, _ = cpu_rag.run(None, feeds_rag)
                o_cuda, sf_cuda, _ = cuda_rag.run(None, feeds_rag)
                np.testing.assert_allclose(o_cuda, o_cpu, rtol=2e-3, atol=2e-3)
                np.testing.assert_allclose(sf_cuda, sf_cpu, rtol=1e-3, atol=1e-3)

    def test_paged_attention_xqa_spec_dec_tree_parent_ids(self):
        # H256 group-size 6 (num_heads=24, kv_num_heads=4) with W=16 (>8) branching tree!
        nh, nkv, hd = 24, 4, 256
        past_len = 64
        parents_seq = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10, 2, 12, 0, 14]
        W = len(parents_seq)
        blk_size = 256
        num_blks = 4
        scale = 1.0 / math.sqrt(hd)

        rng = np.random.default_rng(19)
        q = (rng.standard_normal((W, nh, hd)) * 0.2).astype(np.float16)
        k_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        v_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        k_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        v_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        k_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        v_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)

        k_all = np.concatenate([k_cache[0, :past_len], k_new], axis=0).astype(np.float32)
        v_all = np.concatenate([v_cache[0, :past_len], v_new], axis=0).astype(np.float32)
        ref_out = np.empty((W, nh * hd), dtype=np.float16)
        for u in range(W):
            allowed = list(range(past_len)) + [past_len + a for a in _ancestors(parents_seq, u)]
            ku = np.repeat(k_all[allowed], nh // nkv, axis=1)
            vu = np.repeat(v_all[allowed], nh // nkv, axis=1)
            scores = np.einsum("hd,lhd->hl", q[u].astype(np.float32), ku) * scale
            probs = _softmax(scores, axis=-1)
            ref_out[u] = np.einsum("hl,lhd->hd", probs, vu).reshape(-1).astype(np.float16)

        inputs = ["q", "k", "v", "kc", "vc", "cu", "past", "bt"] + [""] * 8 + ["meta"] + [""] * 6 + ["parents"]
        node = helper.make_node(
            "PagedAttention",
            inputs,
            ["out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=1,
            scale=scale,
        )
        g = helper.make_graph(
            [node],
            "pa_tree",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, nh * hd]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, nkv * hd]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, nkv * hd]),
                helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, nh * hd]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        (out_np,) = sess.run(
            None,
            {
                "q": q.reshape(W, nh * hd),
                "k": k_new.reshape(W, nkv * hd),
                "v": v_new.reshape(W, nkv * hd),
                "kc": k_cache,
                "vc": v_cache,
                "cu": np.array([0, W], dtype=np.int32),
                "past": np.array([past_len], dtype=np.int32),
                "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
                "meta": np.array([W, past_len + W, past_len], dtype=np.int32),
                "parents": np.array(parents_seq, dtype=np.int32),
            },
        )
        np.testing.assert_allclose(out_np, ref_out, rtol=3e-3, atol=3e-3)

    def test_varlen_causal_conv_wide_tree_zero_capacity(self):
        # W=28 (> pad + kConvBodyTokensPerTile = 19) with state_update_capacity=0 must stay on the tree path.
        B, W, C, K = 1, 28, 64, 4
        parents_seq = [-1] + [u // 2 for u in range(W - 1)]
        cu_seqlens = np.array([0, W], dtype=np.int32)

        rng = np.random.default_rng(23)
        x = rng.standard_normal((B * W, C)).astype(np.float16)
        w = (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16)
        bias = (rng.standard_normal((C,)) * 0.1).astype(np.float16)
        init_state = rng.standard_normal((B, C, K - 1)).astype(np.float16)

        ref_out = np.empty_like(x)
        for u in range(W):
            anc = _ancestors(parents_seq, u)
            taps = []
            need_state = K - len(anc)
            if need_state > 0:
                for s_idx in range(K - 1 - need_state, K - 1):
                    taps.append(init_state[0, :, s_idx].astype(np.float32))
            for node in anc[-K:]:
                taps.append(x[node].astype(np.float32))
            val = (np.stack(taps, axis=-1) * w[:, 0, :].astype(np.float32)).sum(axis=-1) + bias.astype(np.float32)
            ref_out[u] = (val * _sigmoid(val)).astype(np.float16)

        node = helper.make_node(
            "VarlenCausalConvWithState",
            ["x", "w", "cu", "b", "init", "", "", "", "", "", "", "", "", "parents"],
            ["y", "final_state"],
            domain="com.microsoft",
            activation="silu",
            state_update_capacity=0,
        )
        g = helper.make_graph(
            [node],
            "conv_tree_wide",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT16, [W, C]),
                helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                helper.make_tensor_value_info("init", TensorProto.FLOAT16, [1, C, K - 1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT16, [W, C]),
                helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [1, C, K - 1]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        y_np, _ = sess.run(
            None,
            {
                "x": x,
                "w": w,
                "cu": cu_seqlens,
                "b": bias,
                "init": init_state,
                "parents": np.array(parents_seq, dtype=np.int32),
            },
        )
        np.testing.assert_allclose(y_np, ref_out, rtol=2e-3, atol=2e-3)

    def test_gated_delta_net_ragged_batch_and_cap32(self):
        # Ragged B=2 where seq 0 is linear S=1 (-2) and seq 1 is a W=32 tree with state_update_capacity=32.
        hq, hk, hv, dk, dv = 16, 16, 48, 128, 128
        W1 = 32
        parents_1 = [-1, *[u // 2 for u in range(W1 - 1)]]
        parents_all = np.array([-2, *parents_1], dtype=np.int32)
        total_tok = 1 + W1
        cap = 32
        scale = 1.0 / math.sqrt(dk)

        rng = np.random.default_rng(29)
        q = rng.standard_normal((total_tok, hq, dk)).astype(np.float16)
        k = rng.standard_normal((total_tok, hk, dk)).astype(np.float16)
        v = rng.standard_normal((total_tok, hv, dv)).astype(np.float16)
        decay_raw = rng.standard_normal((total_tok, hv)).astype(np.float16)
        beta_raw = rng.standard_normal((total_tok, hv)).astype(np.float16)
        s0 = (rng.standard_normal((2, hv, dv, dk)) * 0.1).astype(np.float32)
        a_log = np.zeros((hv,), dtype=np.float32)
        dt_bias = np.zeros((hv,), dtype=np.float32)

        ref_out = np.empty_like(v)
        for b_idx, (t_start, seq_parents) in enumerate([(0, [-1]), (1, parents_1)]):
            states = {-1: s0[b_idx].copy()}
            for u, p_id in enumerate(seq_parents):
                tok = t_start + u
                p_state = states[p_id].copy()
                qu = _l2_normalize(q[tok].astype(np.float32), eps=1e-12)
                ku = _l2_normalize(k[tok].astype(np.float32), eps=1e-12)
                g_u = np.exp(-np.exp(a_log) * _softplus(decay_raw[tok].astype(np.float32) + dt_bias))
                b_u = _sigmoid(beta_raw[tok].astype(np.float32))
                next_s = np.empty_like(p_state)
                for h in range(hv):
                    sh = p_state[h] * g_u[h]
                    pred = sh @ ku[h * hk // hv]
                    delta = b_u[h] * (v[tok, h].astype(np.float32) - pred)
                    sh = sh + np.outer(delta, ku[h * hk // hv])
                    next_s[h] = sh
                    ref_out[tok, h] = (sh @ qu[h * hq // hv] * scale).astype(np.float16)
                states[u] = next_s

        su_width = cap * (hv + hk * dk + hv * dv)
        node = helper.make_node(
            "GatedDeltaNet",
            ["q", "k", "v", "cu", "decay", "beta", "s0", "a_log", "dt_bias", "cap_cnt", "su_act", "", "", "parents"],
            ["out", "s_final", "su"],
            domain="com.microsoft",
            gate_activation="softplus",
            beta_activation="sigmoid",
            update_rule="gated_delta",
            qk_l2_norm=1,
            scale=scale,
            state_update_capacity=cap,
        )
        g = helper.make_graph(
            [node],
            "gdn_ragged_tree",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [total_tok, hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [total_tok, hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [total_tok, hv, dv]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [total_tok, hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [total_tok, hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [total_tok]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [total_tok, hv, dv]),
                helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("su", TensorProto.FLOAT, [2, su_width]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        out_np, _, _ = sess.run(
            None,
            {
                "q": q,
                "k": k,
                "v": v,
                "cu": np.array([0, 1, total_tok], dtype=np.int32),
                "decay": decay_raw,
                "beta": beta_raw,
                "s0": s0,
                "a_log": a_log,
                "dt_bias": dt_bias,
                "cap_cnt": np.array([0, W1], dtype=np.int32),
                "su_act": np.array([2], dtype=np.int32),
                "parents": parents_all,
            },
        )
        np.testing.assert_allclose(out_np, ref_out, rtol=2e-3, atol=2e-3)

    def test_paged_attention_portable_fallback_and_sliding_window_tree(self):
        # group_size=4 (nh=16, nkv=4, non-XQA) exercises PagedDecodeSplitKV tree masking across window sizes
        # (including local_win=2 shorter than branch depth 4), omitted attention_metadata, and do_rotary=1.
        nh, nkv, hd = 16, 4, 128
        past_len = 40
        parents_seq = [-1, 0, 0, 2, 3, 4, 1, 6, 7, 2, 9, 10]
        W = len(parents_seq)
        blk_size = 256
        num_blks = 2
        scale = 1.0 / math.sqrt(hd)

        rng = np.random.default_rng(31)
        q = (rng.standard_normal((W, nh, hd)) * 0.2).astype(np.float16)
        k_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        v_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        k_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        v_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        k_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        v_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)

        k_all = np.concatenate([k_cache[0, :past_len], k_new], axis=0).astype(np.float32)
        v_all = np.concatenate([v_cache[0, :past_len], v_new], axis=0).astype(np.float32)
        for local_win, with_meta in ((24, True), (2, True), (-1, False)):
            with self.subTest(local_win=local_win, with_meta=with_meta):
                ref_out = np.empty((W, nh * hd), dtype=np.float16)
                for u in range(W):
                    anc = _ancestors(parents_seq, u)
                    if local_win > 0:
                        kept_anc = anc[-local_win:]
                        past_keep = max(0, local_win - len(anc))
                        allowed = list(range(max(0, past_len - past_keep), past_len)) + [past_len + a for a in kept_anc]
                    else:
                        allowed = list(range(past_len)) + [past_len + a for a in anc]
                    ku = np.repeat(k_all[allowed], nh // nkv, axis=1)
                    vu = np.repeat(v_all[allowed], nh // nkv, axis=1)
                    scores = np.einsum("hd,lhd->hl", q[u].astype(np.float32), ku) * scale
                    probs = _softmax(scores, axis=-1)
                    ref_out[u] = np.einsum("hl,lhd->hd", probs, vu).reshape(-1).astype(np.float16)

                inputs = (
                    ["q", "k", "v", "kc", "vc", "cu", "past", "bt"]
                    + [""] * 8
                    + (["meta"] if with_meta else [""])
                    + [""] * 6
                    + ["parents"]
                )
                node = helper.make_node(
                    "PagedAttention",
                    inputs,
                    ["out"],
                    domain="com.microsoft",
                    num_heads=nh,
                    kv_num_heads=nkv,
                    is_causal=1,
                    local_window_size=local_win,
                    scale=scale,
                )
                graph_inputs = [
                    helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, nh * hd]),
                    helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, nkv * hd]),
                    helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, nkv * hd]),
                    helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                    helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                    helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                    helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                    helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                    helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
                ]
                if with_meta:
                    graph_inputs.insert(8, helper.make_tensor_value_info("meta", TensorProto.INT32, [3]))
                g = helper.make_graph(
                    [node],
                    "pa_tree_fallback",
                    graph_inputs,
                    [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, nh * hd])],
                )
                m = helper.make_model(
                    g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                sess = _make_cuda_session(self.ort, m)
                if sess is None:
                    self.skipTest("CUDAExecutionProvider session unavailable")

                feeds = {
                    "q": q.reshape(W, nh * hd),
                    "k": k_new.reshape(W, nkv * hd),
                    "v": v_new.reshape(W, nkv * hd),
                    "kc": k_cache.copy(),
                    "vc": v_cache.copy(),
                    "cu": np.array([0, W], dtype=np.int32),
                    "past": np.array([past_len], dtype=np.int32),
                    "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
                    "parents": np.array(parents_seq, dtype=np.int32),
                }
                if with_meta:
                    feeds["meta"] = np.array([W, past_len + W, past_len], dtype=np.int32)
                (out_np,) = sess.run(None, feeds)
                np.testing.assert_allclose(out_np, ref_out, rtol=3e-3, atol=3e-3)

        # Verify do_rotary=1 assigns identical rotary position (past_len + 1) to siblings in [-1, 0, 0].
        sib_parents = [-1, 0, 0]
        W_sib = 3
        angles = np.outer(np.arange(128, dtype=np.float32), np.linspace(0.01, 0.2, hd // 2, dtype=np.float32))
        cos_c = np.cos(angles).astype(np.float16)
        sin_c = np.sin(angles).astype(np.float16)
        q_sib = np.tile((rng.standard_normal((1, nh * hd)) * 0.2).astype(np.float16), (W_sib, 1))
        k_sib = np.tile((rng.standard_normal((1, nkv * hd)) * 0.2).astype(np.float16), (W_sib, 1))
        v_sib = np.tile((rng.standard_normal((1, nkv * hd)) * 0.2).astype(np.float16), (W_sib, 1))
        rot_inputs = (
            ["q", "k", "v", "kc", "vc", "cu", "past", "bt", "cos", "sin"] + [""] * 6 + ["meta"] + [""] * 6 + ["parents"]
        )
        rot_node = helper.make_node(
            "PagedAttention",
            rot_inputs,
            ["out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=1,
            do_rotary=1,
            scale=scale,
        )
        g_rot = helper.make_graph(
            [rot_node],
            "pa_tree_rotary",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W_sib, nh * hd]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W_sib, nkv * hd]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W_sib, nkv * hd]),
                helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                helper.make_tensor_value_info("cos", TensorProto.FLOAT16, [128, hd // 2]),
                helper.make_tensor_value_info("sin", TensorProto.FLOAT16, [128, hd // 2]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W_sib]),
            ],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W_sib, nh * hd])],
        )
        sess_rot = _make_cuda_session(
            self.ort,
            helper.make_model(
                g_rot, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            ),
        )
        if sess_rot is not None:
            (out_rot,) = sess_rot.run(
                None,
                {
                    "q": q_sib,
                    "k": k_sib,
                    "v": v_sib,
                    "kc": k_cache.copy(),
                    "vc": v_cache.copy(),
                    "cu": np.array([0, W_sib], dtype=np.int32),
                    "past": np.array([past_len], dtype=np.int32),
                    "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
                    "cos": cos_c,
                    "sin": sin_c,
                    "meta": np.array([W_sib, past_len + W_sib, past_len], dtype=np.int32),
                    "parents": np.array(sib_parents, dtype=np.int32),
                },
            )
            # Identical Q/K/V and identical ancestor chains [0, 1] vs [0, 2] at depth 1 must produce identical outputs!
            np.testing.assert_allclose(out_rot[1], out_rot[2], rtol=1e-3, atol=1e-3)

    def test_matmul_nbits_fp16_and_bf16_short_gemm_m9_to_32(self):
        # Verify FP16 and BF16 Tensor-Core INT4 ShortGemm across M in {9, 16, 24, 32} (both KWarps=8 and KWarps=4).
        rng = np.random.default_rng(43)
        for n_cols in (256, 5120):
            k_cols = 512
            weights = rng.integers(0, 256, (n_cols, k_cols // 32, 16), dtype=np.uint8)
            q = np.empty((n_cols, k_cols), dtype=np.float64)
            q[:, 0::2] = (weights & 0x0F).reshape(n_cols, k_cols // 2)
            q[:, 1::2] = (weights >> 4).reshape(n_cols, k_cols // 2)
            raw_scales = rng.uniform(0.002, 0.02, (n_cols, k_cols // 32)) * rng.choice(
                (-1.0, 1.0), (n_cols, k_cols // 32)
            )
            # FP16 test
            scales_fp16 = raw_scales.astype(np.float16)
            deq_fp16 = (q - 8.0) * np.repeat(scales_fp16.astype(np.float64), 32, axis=1)
            node_fp16 = helper.make_node(
                "MatMulNBits",
                ["A", "B", "scales"],
                ["Y"],
                domain="com.microsoft",
                N=n_cols,
                K=k_cols,
                bits=4,
                block_size=32,
            )
            g_fp16 = helper.make_graph(
                [node_fp16],
                "fp16_short_gemm",
                [helper.make_tensor_value_info("A", TensorProto.FLOAT16, ["M", k_cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", n_cols])],
                [
                    helper.make_tensor("B", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
                    helper.make_tensor(
                        "scales", TensorProto.FLOAT16, list(scales_fp16.shape), scales_fp16.tobytes(), raw=True
                    ),
                ],
            )
            m_fp16 = helper.make_model(
                g_fp16, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )
            so = self.ort.SessionOptions()
            so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
            ep_devs = [d for d in self.ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
            if not ep_devs:
                self.skipTest("CUDAExecutionProvider device unavailable")
            so.add_provider_for_devices([ep_devs[0]], {})
            sess_fp16 = self.ort.InferenceSession(m_fp16.SerializeToString(), sess_options=so)
            for m_rows in (9, 16, 24, 32):
                a_fp16 = rng.standard_normal((m_rows, k_cols)).astype(np.float16)
                (actual,) = sess_fp16.run(None, {"A": a_fp16})
                expected = (a_fp16.astype(np.float64) @ deq_fp16.T).astype(np.float16)
                np.testing.assert_allclose(actual, expected, rtol=5e-3, atol=5e-3)

            # BF16 test
            f32_bits = np.ascontiguousarray(raw_scales, dtype=np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
            scales_bf16_f32 = f32_bits.view(np.float32)
            scales_bf16_u16 = (f32_bits >> 16).astype(np.uint16)
            deq_bf16 = (q - 8.0) * np.repeat(scales_bf16_f32.astype(np.float64), 32, axis=1)
            node_bf16 = helper.make_node(
                "MatMulNBits",
                ["A_bf16", "B", "scales"],
                ["Y_bf16"],
                domain="com.microsoft",
                N=n_cols,
                K=k_cols,
                bits=4,
                block_size=32,
            )
            g_bf16 = helper.make_graph(
                [
                    helper.make_node("Cast", ["A"], ["A_bf16"], to=TensorProto.BFLOAT16),
                    node_bf16,
                    helper.make_node("Cast", ["Y_bf16"], ["Y"], to=TensorProto.FLOAT),
                ],
                "bf16_short_gemm",
                [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", k_cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n_cols])],
                [
                    helper.make_tensor("B", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
                    helper.make_tensor(
                        "scales", TensorProto.BFLOAT16, list(scales_bf16_u16.shape), scales_bf16_u16.tobytes(), raw=True
                    ),
                ],
            )
            m_bf16 = helper.make_model(
                g_bf16, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )
            sess_bf16 = self.ort.InferenceSession(m_bf16.SerializeToString(), sess_options=so)
            for m_rows in (9, 16, 24, 32):
                a_raw = rng.standard_normal((m_rows, k_cols)).astype(np.float32)
                a_bf16 = (a_raw.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
                (actual,) = sess_bf16.run(None, {"A": a_bf16})
                expected = a_bf16.astype(np.float64) @ deq_bf16.T
                np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-2)

    def test_split_swiglu_single_input_fusion_and_vec128_bit_exact(self):
        # Verify Split(axis=-1) + Sigmoid + Mul + Mul fuses to 1-input SwiGLU (eliminating Split)
        # and matches unfused ORT_DISABLE_ALL bit-for-bit across aligned Vec128 and scalar fallback widths.
        ep_devs = [d for d in self.ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
        if not ep_devs:
            self.skipTest("CUDAExecutionProvider device unavailable")

        rng = np.random.default_rng(77)
        for cols, use_split_input in ((256, False), (256, True), (122, False)):
            nodes = []
            inits = []
            if use_split_input:
                sp_arr = np.array([cols, cols], dtype=np.int64)
                inits.append(helper.make_tensor("sp", TensorProto.INT64, [2], sp_arr.tobytes(), raw=True))
                nodes.append(helper.make_node("Split", ["X", "sp"], ["G", "U"], axis=-1))
            else:
                nodes.append(helper.make_node("Split", ["X"], ["G", "U"], axis=-1, num_outputs=2))
            nodes.extend(
                [
                    helper.make_node("Sigmoid", ["G"], ["S"]),
                    helper.make_node("Mul", ["G", "S"], ["GS"]),
                    helper.make_node("Mul", ["GS", "U"], ["Y"]),
                ]
            )
            g = helper.make_graph(
                nodes,
                "split_swiglu_test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT16, ["M", 2 * cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", cols])],
                inits,
            )
            m = helper.make_model(
                g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

            # Also build the QuickGelu + Mul reference (which Level-2 QuickGeluFusion produces before SwiGluFusion)
            # to verify 0-ULP bit-for-bit identity of 1-input SwiGLU + SwiGLUVec128Kernel.
            qg_nodes = [
                nodes[0],
                helper.make_node("QuickGelu", ["G"], ["GS"], domain="com.microsoft", alpha=1.0),
                nodes[-1],
            ]
            g_qg = helper.make_graph(
                qg_nodes,
                "split_quickgelu_ref",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT16, ["M", 2 * cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", cols])],
                inits,
            )
            m_qg = helper.make_model(
                g_qg, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

            so_ref = self.ort.SessionOptions()
            so_ref.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            so_ref.add_provider_for_devices([ep_devs[0]], {})
            sess_ref = self.ort.InferenceSession(m.SerializeToString(), sess_options=so_ref)
            sess_qg_ref = self.ort.InferenceSession(m_qg.SerializeToString(), sess_options=so_ref)

            with tempfile.TemporaryDirectory() as prof_dir:
                prof_prefix = os.path.join(prof_dir, "swiglu_fus_")
                so_opt = self.ort.SessionOptions()
                so_opt.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so_opt.enable_profiling = True
                so_opt.profile_file_prefix = prof_prefix
                so_opt.add_provider_for_devices([ep_devs[0]], {})
                sess_opt = self.ort.InferenceSession(m.SerializeToString(), sess_options=so_opt)

                for m_rows in (16, 1024):
                    x = rng.uniform(-8.0, 8.0, size=(m_rows, 2 * cols)).astype(np.float16)
                    (y_ref,) = sess_ref.run(None, {"X": x})
                    (y_qg_ref,) = sess_qg_ref.run(None, {"X": x})
                    (y_opt,) = sess_opt.run(None, {"X": x})
                    # 0-ULP bit-for-bit identical to Split + QuickGelu + Mul, and within 1 ULP of decomposed Sigmoid.
                    np.testing.assert_array_equal(y_opt.view(np.uint16), y_qg_ref.view(np.uint16))
                    np.testing.assert_allclose(y_opt, y_ref, rtol=5e-3, atol=5e-3)

                pfile = sess_opt.end_profiling()
                with open(pfile, encoding="utf-8") as f:
                    ev = json.load(f)
            op_names = [
                (e.get("args") or {}).get("op_name") for e in ev if isinstance(e, dict) and e.get("cat") == "Node"
            ]
            self.assertIn("SwiGLU", op_names)
            self.assertNotIn("Split", op_names)

    def test_paged_attention_kv_append_only_metadata(self):
        # Non-causal PagedAttention with attention_metadata[2] == -2 appends exact normalized/rotated K/V
        # while skipping attention compute and zeroing output.
        nh, nkv, hd = 8, 4, 64
        past_len, q_len = 12, 16
        blk_size, num_blks = 256, 2
        rng = np.random.default_rng(91)
        qkv = (rng.standard_normal((q_len, (nh + 2 * nkv) * hd)) * 0.25).astype(np.float16)
        kc0 = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        vc0 = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        kc0[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        vc0[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        cos_c = np.ones((128, hd // 2), dtype=np.float16)
        sin_c = np.zeros((128, hd // 2), dtype=np.float16)
        qn = np.ones((hd,), dtype=np.float16)
        kn = np.ones((hd,), dtype=np.float16)

        kc_id = helper.make_node("Add", ["kc", "zero"], ["kc_buf"])
        vc_id = helper.make_node("Add", ["vc", "zero"], ["vc_buf"])
        inputs = [
            "qkv",
            "",
            "",
            "kc_buf",
            "vc_buf",
            "cu",
            "past",
            "bt",
            "cos",
            "sin",
            "",
            "",
            "qn",
            "kn",
            "",
            "",
            "meta",
        ]
        node = helper.make_node(
            "PagedAttention",
            inputs,
            ["out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=0,
            do_rotary=1,
            rotary_interleaved=0,
            qk_norm_epsilon=1e-6,
        )
        rsum = helper.make_node("ReduceMean", ["out"], ["out_mean"], keepdims=0)
        dep = helper.make_node("Mul", ["out_mean", "zero"], ["dep"])
        pk_node = helper.make_node("Add", ["kc_buf", "dep"], ["pk"])
        pv_node = helper.make_node("Add", ["vc_buf", "dep"], ["pv"])
        g = helper.make_graph(
            [kc_id, vc_id, node, rsum, dep, pk_node, pv_node],
            "pa_kv_append_only",
            [
                helper.make_tensor_value_info("qkv", TensorProto.FLOAT16, [q_len, (nh + 2 * nkv) * hd]),
                helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("zero", TensorProto.FLOAT16, [1]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                helper.make_tensor_value_info("cos", TensorProto.FLOAT16, [128, hd // 2]),
                helper.make_tensor_value_info("sin", TensorProto.FLOAT16, [128, hd // 2]),
                helper.make_tensor_value_info("qn", TensorProto.FLOAT16, [hd]),
                helper.make_tensor_value_info("kn", TensorProto.FLOAT16, [hd]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [q_len, nh * hd]),
                helper.make_tensor_value_info("pk", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("pv", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        base_feed = {
            "qkv": qkv,
            "zero": np.zeros((1,), dtype=np.float16),
            "cu": np.array([0, q_len], dtype=np.int32),
            "past": np.array([past_len], dtype=np.int32),
            "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
            "cos": cos_c,
            "sin": sin_c,
            "qn": qn,
            "kn": kn,
        }
        _, pk_ref, pv_ref = sess.run(
            None,
            {
                **base_feed,
                "kc": kc0.copy(),
                "vc": vc0.copy(),
                "meta": np.array([q_len, past_len + q_len, 0], dtype=np.int32),
            },
        )
        out_fast, pk_fast, pv_fast = sess.run(
            None,
            {
                **base_feed,
                "kc": kc0.copy(),
                "vc": vc0.copy(),
                "meta": np.array([q_len, past_len + q_len, -2], dtype=np.int32),
            },
        )
        np.testing.assert_array_equal(pk_fast.view(np.uint16), pk_ref.view(np.uint16))
        np.testing.assert_array_equal(pv_fast.view(np.uint16), pv_ref.view(np.uint16))
        np.testing.assert_array_equal(out_fast, np.zeros_like(out_fast))


if __name__ == "__main__":
    unittest.main()
