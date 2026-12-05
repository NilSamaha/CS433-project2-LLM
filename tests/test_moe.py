"""Small CPU checks for sparse MoE and checkpoint/FLOP compatibility."""
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import torch

from nanochat.checkpoint_manager import build_model, load_checkpoint, save_checkpoint
from nanochat.gpt import GPT, GPTConfig, SparseMoE


class SparseMoETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.config = GPTConfig(sequence_len=8, vocab_size=64, n_layer=2,
                                n_head=2, n_kv_head=2, n_embd=8,
                                window_pattern="L", moe_experts=4)

    def test_sparse_dispatch_gradients_and_utilization(self):
        moe = SparseMoE(self.config)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[:, :4] = 5 * torch.eye(4)
            for expert in moe.experts:
                expert.c_proj.weight.normal_(std=0.1)
        calls = [0] * 4
        hooks = [expert.register_forward_pre_hook(
            lambda module, args, i=i: calls.__setitem__(i, args[0].shape[0]))
            for i, expert in enumerate(moe.experts)]
        x = torch.eye(8)[:4, :].repeat_interleave(2, dim=0).requires_grad_()
        output = moe(x)
        (output.square().sum() + 0.01 * moe.aux_loss).backward()
        for hook in hooks:
            hook.remove()
        self.assertEqual(calls, [2, 2, 2, 2])
        self.assertEqual(moe.utilization.tolist(), [2, 2, 2, 2])
        self.assertTrue(torch.count_nonzero(moe.router.weight.grad))
        for expert in moe.experts:
            self.assertTrue(torch.count_nonzero(expert.c_fc.weight.grad))
            self.assertTrue(torch.count_nonzero(expert.c_proj.weight.grad))

    def test_empty_experts_keep_muon_gradients(self):
        moe = SparseMoE(self.config)
        with torch.no_grad():
            moe.router.weight.fill_(0)
        moe(torch.ones(2, 8)).sum().backward()
        self.assertEqual(moe.utilization.sum().item(), 2)
        self.assertTrue(all(e.c_fc.weight.grad is not None and e.c_proj.weight.grad is not None
                            for e in moe.experts))

    def test_auxiliary_loss_trains_router(self):
        moe = SparseMoE(self.config)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[0, 0] = 1
        moe(torch.ones(8, 8))
        moe.aux_loss.backward()
        self.assertTrue(torch.count_nonzero(moe.router.weight.grad))

    def test_eight_expert_top1_dispatch(self):
        moe = SparseMoE(replace(self.config, moe_experts=8))
        with torch.no_grad():
            moe.router.weight.copy_(5 * torch.eye(8))
            for expert in moe.experts:
                expert.c_fc.weight.fill_(0.1)
                expert.c_proj.weight.fill_(0.1)
        calls = [0] * 8
        hooks = [expert.register_forward_pre_hook(
            lambda module, args, i=i: calls.__setitem__(i, args[0].shape[0]))
            for i, expert in enumerate(moe.experts)]
        output = moe(torch.eye(8))
        output.sum().backward()
        for hook in hooks:
            hook.remove()
        self.assertEqual(calls, [1] * 8)
        self.assertEqual(moe.utilization.tolist(), [1] * 8)
        self.assertTrue(torch.count_nonzero(moe.router.weight.grad))
        self.assertTrue(all(torch.count_nonzero(expert.c_fc.weight.grad) and
                            torch.count_nonzero(expert.c_proj.weight.grad) for expert in moe.experts))

    def test_top2_dispatch_weights_gradients_and_utilization(self):
        config = replace(self.config, moe_top_k=2, moe_expert_hidden_multiplier=2)
        moe = SparseMoE(config)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[:, :4] = torch.tensor([
                [5., 0., 0., 4.], [4., 5., 0., 0.],
                [0., 4., 5., 0.], [0., 0., 4., 5.]])
            for i, expert in enumerate(moe.experts):
                expert.c_fc.weight.fill_(0.2 * (i + 1))
                expert.c_proj.weight.fill_(0.1 * (i + 1))
        calls = [0] * 4
        hooks = [expert.register_forward_pre_hook(
            lambda module, args, i=i: calls.__setitem__(i, args[0].shape[0]))
            for i, expert in enumerate(moe.experts)]
        x = torch.eye(8)[:4].repeat_interleave(2, dim=0)
        output = moe(x)
        for hook in hooks:
            hook.remove()
        with torch.no_grad():
            probabilities = moe.router(x).softmax(dim=-1)
            selected, choices = probabilities.topk(2, dim=-1)
            weights = selected / selected.sum(dim=-1, keepdim=True)
            expected = torch.stack([sum(weights[token, slot] * moe.experts[choices[token, slot].item()](x[token])
                                        for slot in range(2)) for token in range(len(x))])
        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertEqual(calls, [4] * 4)
        self.assertEqual(moe.utilization.tolist(), [4] * 4)
        self.assertEqual(moe.experts[0].c_fc.out_features, 2 * config.n_embd)
        (output.square().sum() + 0.01 * moe.aux_loss).backward()
        self.assertTrue(torch.count_nonzero(moe.router.weight.grad))
        self.assertTrue(all(torch.count_nonzero(expert.c_fc.weight.grad) and
                            torch.count_nonzero(expert.c_proj.weight.grad) for expert in moe.experts))

    def test_checkpoint_and_optimizer_groups(self):
        with torch.device("meta"):
            model = GPT(self.config, pad_vocab_size_to=1)
        model.to_empty(device="cpu")
        model.init_weights()
        optimizer = model.setup_optimizer()
        grouped = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual({id(p) for p in grouped}, {id(p) for p in model.parameters()})
        with tempfile.TemporaryDirectory() as directory:
            save_checkpoint(directory, 1, model.state_dict(), None,
                            {"model_config": asdict(model.config)})
            weights, _, metadata = load_checkpoint(directory, 1, "cpu")
            restored = GPT(GPTConfig(**metadata["model_config"]), pad_vocab_size_to=1)
            restored.load_state_dict(weights, strict=True)
            self.assertEqual(restored.config.moe_experts, 4)

        dense_config = asdict(self.config)
        dense_config.pop("moe_experts")
        dense_config.pop("moe_aux_loss_coef")
        old = GPT(GPTConfig(**dense_config), pad_vocab_size_to=1)
        new = GPT(GPTConfig(**json.loads(json.dumps(dense_config))), pad_vocab_size_to=1)
        new.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(new.config.moe_experts, 0)

    def test_exp12_checkpoint_without_new_config_fields(self):
        config = replace(self.config, n_embd=32)
        with torch.device("meta"):
            model = GPT(config, pad_vocab_size_to=1)
        model.to_empty(device="cpu")
        model.init_weights()
        model.eval()
        old_config = asdict(config)
        old_config.pop("moe_top_k")
        old_config.pop("moe_expert_hidden_multiplier")
        with tempfile.TemporaryDirectory() as directory:
            save_checkpoint(directory, 1, model.state_dict(), None,
                            {"model_config": old_config})
            tokenizer = type("TokenizerStub", (), {"get_vocab_size": lambda self: 64})()
            with patch("nanochat.checkpoint_manager.get_tokenizer", return_value=tokenizer):
                restored, _, _ = build_model(directory, 1, torch.device("cpu"), "eval")
            self.assertEqual(restored.config.moe_top_k, 1)
            self.assertEqual(restored.config.moe_expert_hidden_multiplier, 4)
            idx = torch.randint(0, 64, (1, 8))
            with torch.no_grad():
                self.assertTrue(torch.equal(model(idx), restored(idx)))

    def test_new_variants_optimizer_group_coverage(self):
        for config in (replace(self.config, moe_experts=8),
                       replace(self.config, moe_top_k=2, moe_expert_hidden_multiplier=2)):
            with self.subTest(experts=config.moe_experts, top_k=config.moe_top_k):
                with torch.device("meta"):
                    model = GPT(replace(config, n_embd=32), pad_vocab_size_to=1)
                model.to_empty(device="cpu")
                model.init_weights()
                optimizer = model.setup_optimizer()
                grouped = [p for group in optimizer.param_groups for p in group["params"]]
                self.assertEqual({id(p) for p in grouped}, {id(p) for p in model.parameters()})
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_official_flop_verifier_dense_and_moe(self):
        base = [sys.executable, "-m", "scripts.check_flops", "--depth", "2",
                "--aspect-ratio", "64", "--head-dim", "64",
                "--max-seq-len", "32", "--vocab-size", "256"]
        for extra in ([], ["--moe-experts", "4"], ["--moe-experts", "8"],
                      ["--moe-experts", "4", "--moe-top-k", "2", "--moe-expert-hidden-multiplier", "2"]):
            with self.subTest(extra=extra):
                completed = subprocess.run(base + extra, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_legacy_swiglu_checkpoint(self):
        legacy_config = asdict(self.config)
        legacy_config.update(moe_experts=0, mlp_variant="swiglu")
        old_model = GPT(GPTConfig(**legacy_config), pad_vocab_size_to=1)
        legacy_config.pop("mlp_variant")
        legacy_config.pop("moe_experts")
        legacy_config.pop("moe_aux_loss_coef")
        with tempfile.TemporaryDirectory() as directory:
            save_checkpoint(directory, 1, old_model.state_dict(), None,
                            {"model_config": legacy_config})
            tokenizer = type("TokenizerStub", (), {"get_vocab_size": lambda self: 64})()
            with patch("nanochat.checkpoint_manager.get_tokenizer", return_value=tokenizer):
                restored, _, _ = build_model(directory, 1, torch.device("cpu"), "eval")
            self.assertEqual(restored.config.mlp_variant, "swiglu")
            self.assertEqual(restored.transformer.h[0].mlp.c_proj.weight.shape[1], 21)


if __name__ == "__main__":
    unittest.main()
