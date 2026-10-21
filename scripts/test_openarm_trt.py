"""CPU checks for the export adapter; no TensorRT/GPU dependency."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch

from fastwam.models.wan22 import mot
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.wan_video_dit import DiTBlock, precompute_freqs_cis
from open_eval.trt import VideoPrefill, export_ops, video_inputs
from open_eval.trt_action import ActionForward, ActionVJP, trace_vjp
from torch.nn.attention import sdpa_kernel, SDPBackend


class Expert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads, self.attn_head_dim = 2, 8
        self.blocks = torch.nn.ModuleList([DiTBlock(16, 8, 2, 32) for _ in range(2)])


class ExportTests(unittest.TestCase):
    def test_traced_vjp_matches_autograd_with_changing_prior_and_sigma(self):
        torch.manual_seed(42)
        action = ActionDiT(16, 16, 32, 16, 8, 1e-6, 2, 8, 2)
        model = mot.MoT({"video": Expert(), "action": action}).eval().requires_grad_(False)
        freqs = action.get_freqs(5)
        inputs = (torch.randn(1, 5, 16), torch.randn(1, 8), freqs.real.float(), freqs.imag.float(),
                  torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool),
                  torch.ones(5, 9, dtype=torch.bool), *[torch.randn(1, 4, 16) for _ in range(4)])
        forward = ActionForward(model)
        prior = torch.randn(1, 5, 16)
        weights = torch.linspace(0, 1, 5).reshape(1, 5, 1)
        graph = trace_vjp(ActionVJP(forward), (prior, weights, torch.tensor(.5), *inputs))
        for sigma in (1., .35):
            sigma = torch.tensor(sigma)
            prior = prior + .25
            with export_ops(), sdpa_kernel(SDPBackend.MATH), torch.enable_grad():
                x = inputs[0].clone().requires_grad_(True)
                velocity = forward(x, *inputs[1:])
                clean = x - sigma * velocity
                correction, = torch.autograd.grad(clean, x, ((prior-clean)*(1-weights)).detach())
            actual = graph(prior, weights, sigma, *inputs)
            torch.testing.assert_close(actual[0], velocity.detach(), atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(actual[1], correction, atol=1e-5, rtol=1e-4)
            self.assertGreater(float(actual[1][0, -1].norm()), 1e-6)

    def test_export_adapter_preserves_kv_and_action_input_vjp(self):
        torch.manual_seed(8)
        model = mot.MoT({"video": Expert(), "action": Expert()}).eval().bfloat16().requires_grad_(False)
        kwargs = dict(video_tokens=torch.randn(1, 4, 16).bfloat16(),
                      video_freqs=precompute_freqs_cis(8, 4)[:, None, :],
                      video_t_mod=torch.randn(1, 6, 16).bfloat16(),
                      video_context=torch.randn(1, 3, 16).bfloat16(),
                      video_context_mask=torch.ones(1, 1, 3, dtype=torch.bool),
                      video_attention_mask=torch.ones(4, 4, dtype=torch.bool))
        original_rope = mot.rope_apply
        with torch.no_grad():
            keys, values = model.prefill_video_cache_tensor(**kwargs)
            with export_ops():
                adapted = VideoPrefill(model)(*video_inputs(kwargs))
        self.assertIs(mot.rope_apply, original_rope)
        for actual, expected in zip(adapted, keys + values):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Cached K/V are constants, but must remain usable by action backward.
        x = torch.randn(1, 2, 16).bfloat16().requires_grad_(True)
        out = model.forward_action_with_video_cache_tensor(
            x, precompute_freqs_cis(8, 2)[:, None, :], kwargs["video_t_mod"],
            kwargs["video_context"], kwargs["video_context_mask"],
            list(adapted[:2]), list(adapted[2:]), torch.ones(2, 6, dtype=torch.bool),
        )
        grad, = torch.autograd.grad(out.float().sum(), x)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.float().norm()), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
