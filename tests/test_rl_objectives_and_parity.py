"""Unit tests for Standard GRPO vs DAPO math and Trainer-Rollout numerical parity auditor."""

from __future__ import annotations

import math
import unittest

from verl_rlvr.rl.objectives import (
    clipped_surrogate_loss,
    compute_group_advantages,
    filter_zero_std_groups,
    schulman_k3_kl,
)
from verl_rlvr.rl.parity_audit import audit_trainer_rollout_parity


class TestRLObjectivesAndParity(unittest.TestCase):
    def test_zero_std_group_detection_and_filtering(self) -> None:
        adv_z, is_z = compute_group_advantages([1.0, 1.0, 1.0, 1.0], variant="grpo")
        self.assertTrue(is_z)
        self.assertEqual(adv_z, [0.0, 0.0, 0.0, 0.0])

        groups = [
            {"prompt_id": "p0", "rewards": [0, 0, 0, 0], "response_tokens": [100, 100, 100, 100]},
            {"prompt_id": "p1", "rewards": [1, 0, 1, 0], "response_tokens": [150, 150, 150, 150]},
            {"prompt_id": "p2", "rewards": [1, 1, 1, 1], "response_tokens": [100, 100, 100, 100]},
        ]
        kept, stats = filter_zero_std_groups(groups)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(stats["zero_std_group_fraction"], 2.0 / 3.0, places=3)
        self.assertEqual(stats["effective_grad_tokens"], 600)
        self.assertEqual(stats["total_tokens"], 1400)

    def test_dapo_clip_higher_and_token_mean_vs_grpo(self) -> None:
        # ratio = exp(0.223) ~= 1.25 -> clipped at 1.20 under GRPO, unclipped under DAPO (1.28)
        logp_old = [[-1.0, -1.0], [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]
        delta = math.log(1.25)
        logp_new = [[-1.0 + delta, -1.0 + delta], [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]
        advs = [1.0, -1.0]

        grpo = clipped_surrogate_loss(logp_new, logp_old, advs, clip_low=0.2, clip_high=0.2, loss_agg_mode="seq-mean-token-mean")
        dapo = clipped_surrogate_loss(logp_new, logp_old, advs, clip_low=0.2, clip_high=0.28, loss_agg_mode="token-mean")
        self.assertGreater(grpo["clip_fraction"], 0.0)
        self.assertEqual(dapo["clip_fraction"], 0.0)
        self.assertNotEqual(grpo["loss"], dapo["loss"])

    def test_schulman_k3_kl_non_negative(self) -> None:
        self.assertEqual(schulman_k3_kl(-1.5, -1.5), 0.0)
        self.assertGreater(schulman_k3_kl(-1.5, -1.2), 0.0)
        self.assertGreater(schulman_k3_kl(-1.2, -1.5), 0.0)

    def test_trainer_rollout_parity_tight_vs_drift(self) -> None:
        rollout = [-1.0, -2.0, -0.5, -3.0]
        tight = [-1.001, -1.999, -0.502, -3.001]
        rep_ok = audit_trainer_rollout_parity(rollout, tight)
        self.assertEqual(rep_ok["parity_status"], "PASS_TIGHT")
        self.assertLess(rep_ok["p99_abs_delta_logp"], 0.01)

        drifted = [-1.35, -2.40, -0.10, -3.50]
        rep_bad = audit_trainer_rollout_parity(rollout, drifted)
        self.assertEqual(rep_bad["parity_status"], "FAIL_HIGH_DRIFT")
        self.assertGreater(rep_bad["p95_is_ratio_drift"], 0.15)


if __name__ == "__main__":
    unittest.main()
