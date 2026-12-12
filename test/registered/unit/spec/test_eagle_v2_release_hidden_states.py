"""EAGLE v2 must release the target's hidden states as soon as the draft has
consumed them.

The target prefill forward leaves a ``[num_tokens, H]`` hidden-state tensor on
``batch_output.logits_output``. With overlap scheduling that batch_output sits in
the result queue until the next iteration, so unless it is dropped it pins the
whole prefill's hidden states on the GPU. ``return_hidden_states=True`` must
still hand them to the caller untouched.

Also: ``MultiLayerEagleDraftWorker._draft_extend_for_prefill`` must not put
token-level target hidden states on the request-level ``next_draft_input``
(``[num_tokens, H]`` there pollutes ``spec_info`` for ``filter_batch``).
"""

import contextlib
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleDraftWorker,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODULE = "sglang.srt.speculative.eagle_worker_v2"
NUM_TOKENS, HIDDEN = 64, 8


def _null_ctx(*args, **kwargs):
    return contextlib.nullcontext()


def _next_draft_input():
    return EagleDraftInput(
        topk_p=torch.zeros(1, 1, device=DEVICE),
        topk_index=torch.zeros(1, 1, dtype=torch.long, device=DEVICE),
        hidden_states=None,
        bonus_tokens=None,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )


def _prefill_worker(return_hidden_states, has_draft=True):
    hidden = torch.zeros(NUM_TOKENS, HIDDEN, dtype=torch.float16, device=DEVICE)
    batch_output = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=hidden, mm_input_embeds=None),
        next_token_ids=torch.zeros(4, dtype=torch.long, device=DEVICE),
        iteration_ids=None,
    )
    draft = SimpleNamespace(parallel_layout=SimpleNamespace(local_dp=False))
    draft._draft_extend_for_prefill = lambda *a, **k: _next_draft_input()
    worker = object.__new__(EAGLEWorkerV2)
    worker._draft_worker = draft if has_draft else None
    worker._target_worker = SimpleNamespace(
        forward_batch_generation=lambda *a, **k: batch_output
    )
    worker.speculative_algorithm = SimpleNamespace(is_standalone=lambda: False)
    batch = SimpleNamespace(
        return_hidden_states=return_hidden_states,
        seq_lens=torch.arange(4),
        global_num_tokens=[NUM_TOKENS],
    )
    return worker, batch, batch_output, hidden


class TestReleaseTargetHiddenStates(CustomTestCase):
    def _run_prefill(self, **kwargs):
        worker, batch, batch_output, hidden = _prefill_worker(**kwargs)
        with (
            patch(f"{MODULE}.draft_tp_context", _null_ctx),
            patch(f"{MODULE}.draft_model_scope", _null_ctx),
            patch(f"{MODULE}.spec_stage_span", _null_ctx),
        ):
            out = EAGLEWorkerV2._forward_prefill_batch(worker, batch)
        return out, batch_output, hidden

    def test_prefill_releases_hidden_states_after_draft(self):
        out, batch_output, hidden = self._run_prefill(return_hidden_states=False)
        self.assertIs(out, batch_output)
        self.assertIsNone(batch_output.logits_output.hidden_states)

    def test_prefill_keeps_hidden_states_when_requested(self):
        out, batch_output, hidden = self._run_prefill(return_hidden_states=True)
        self.assertIs(batch_output.logits_output.hidden_states, hidden)

    def test_rank_without_draft_keeps_the_proxy_hidden_states(self):
        # PP prefill stages without the draft forward the target's tensors on.
        out, batch_output, hidden = self._run_prefill(
            return_hidden_states=False, has_draft=False
        )
        self.assertIs(batch_output.logits_output.hidden_states, hidden)

    def test_multi_layer_prefill_next_draft_input_has_no_hidden_states(self):
        # The request-level next_draft_input must never carry token-level
        # hidden states; decode already sets None and prefill must match.
        ml = "sglang.srt.speculative.multi_layer_eagle_worker_v2"
        target_hidden = torch.zeros(16, HIDDEN, dtype=torch.float16, device=DEVICE)
        runner = SimpleNamespace(
            req_to_token_pool=object(),
            token_to_kv_pool=object(),
            forward=lambda fb: SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.zeros(1, 32, device=DEVICE),
                    hidden_states=None,
                )
            ),
        )
        worker = object.__new__(MultiLayerEagleDraftWorker)
        worker.speculative_num_steps = 1
        worker.topk = 1
        worker.draft_runner_list = [runner]
        worker.use_rejection_sampling = False
        worker.use_fused_draft_sample = False
        worker.chain_mtp_hidden_states = False
        worker.model_config = SimpleNamespace(vocab_size=32)
        worker.speculative_algorithm = SimpleNamespace(is_standalone=lambda: False)
        worker._apply_deferred_mamba_init_to_draft_pools = lambda fb: None
        worker._seed_boundary_kv_stash = lambda fb, h: None
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        with (
            patch(f"{ml}.ForwardBatch") as forward_batch_cls,
            patch(f"{ml}.rotate_input_ids"),
            patch(f"{ml}.maybe_detect_oob"),
        ):

            @dataclass
            class _FakeForwardBatch:
                input_ids: torch.Tensor
                extend_start_loc: torch.Tensor
                extend_seq_lens: torch.Tensor
                extend_seq_lens_cpu: list[int]
                sampling_info: SimpleNamespace
                req_to_token_pool: object = None
                token_to_kv_pool: object = None

            forward_batch_cls.init_new.return_value = _FakeForwardBatch(
                input_ids=torch.zeros(1, device=DEVICE),
                extend_start_loc=torch.zeros(1, dtype=torch.long),
                extend_seq_lens=torch.ones(1, dtype=torch.long),
                extend_seq_lens_cpu=[1],
                sampling_info=SimpleNamespace(temperatures=None, top_ks=None),
            )
            next_draft_input = MultiLayerEagleDraftWorker._draft_extend_for_prefill(
                worker,
                batch,
                target_hidden,
                torch.ones(1, dtype=torch.long, device=DEVICE),
            )
        self.assertIsNone(next_draft_input.hidden_states)
        self.assertEqual(next_draft_input.num_tokens_per_req, 1)

    def test_metadata_buffers_set_buf_writes_topk_without_hidden_states(self):
        # MultiLayerEagleDraftWorker._draft_extend_for_prefill clears
        # hidden_states; MetadataBuffers.set_buf must still publish topk / DSA
        # metadata and zero out any stale hidden_states from prior slot use.
        bufs = object.__new__(MetadataBuffers)
        bufs.output_customized_info = None
        bufs.output_ids = torch.zeros((2, 16), dtype=torch.int32)
        bufs.cached_tokens = torch.zeros((2, 16), dtype=torch.int32)
        bufs.output_topk_p = torch.zeros((2, 16), dtype=torch.float32)
        bufs.output_topk_index = torch.zeros((2, 16), dtype=torch.int64)
        bufs.output_hidden_states = torch.zeros((2, HIDDEN), dtype=torch.float16)
        bufs.output_dsa_topk_indices = torch.full((2, 4), -1, dtype=torch.int32)
        bufs.bootstrap_room = torch.zeros((2, 8), dtype=torch.int64)

        def _req(topk_p, topk_idx, hidden_states, dsa_idx):
            return SimpleNamespace(
                customized_info=None,
                metadata_buffer_index=0,
                output_ids=[11],
                cached_tokens=0,
                cached_tokens_device=0,
                cached_tokens_host=0,
                cached_tokens_storage=0,
                get_mm_token_counts=lambda: (0, 0, 0),
                return_logprob=False,
                return_sampling_mask=False,
                output_topk_p=topk_p,
                output_topk_index=topk_idx,
                hidden_states_tensor=hidden_states,
                output_dsa_topk_indices=dsa_idx,
                bootstrap_room=123,
            )

        req_a = _req(
            torch.tensor([0.9], device=DEVICE),
            torch.tensor([7], dtype=torch.int64, device=DEVICE),
            torch.ones((HIDDEN,), dtype=torch.float16),
            torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        )
        bufs.set_buf(req_a)

        topk_p_b = torch.tensor([0.4, 0.3, 0.2], device=DEVICE)
        topk_idx_b = torch.tensor([10, 20, 30], dtype=torch.int64, device=DEVICE)
        dsa_b = torch.tensor([5, 6, -1, -1], dtype=torch.int32)
        req_b = _req(topk_p_b, topk_idx_b, None, dsa_b)
        bufs.set_buf(req_b)

        self.assertTrue(torch.allclose(bufs.output_topk_p[0, :3], topk_p_b.cpu()))
        self.assertTrue(torch.equal(bufs.output_topk_index[0, :3], topk_idx_b.cpu()))
        self.assertTrue(torch.all(bufs.output_hidden_states[0] == 0))
        self.assertTrue(torch.equal(bufs.output_dsa_topk_indices[0], dsa_b))

        req_c = _req(
            torch.tensor([0.5], device=DEVICE),
            torch.tensor([9], dtype=torch.int64, device=DEVICE),
            None,
            None,
        )
        bufs.set_buf(req_c)
        self.assertTrue(torch.all(bufs.output_dsa_topk_indices[0] == -1))


if __name__ == "__main__":
    unittest.main()
