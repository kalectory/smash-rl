"""The reward gradient and truncation boundary, without a model API or emulator."""
import unittest

try:
    import torch
    from rl.learning import completed, score_centering_loss
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'install requirements-model.txt for learner checks')
class LearningTest(unittest.TestCase):
    def test_reward_increases_the_selected_action_probability(self):
        logits = torch.zeros((1, 2), requires_grad=True)
        target = {'q': [.5, .5], 'selected': 0, 'advantage': 1.}
        loss, metrics = score_centering_loss([target], [logits])
        loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0)
        self.assertGreater(logits.grad[0, 1].item(), 0)
        self.assertAlmostEqual(metrics['score_centering/kl'], 0.)

    def test_truncation_and_error_are_separate_from_completion(self):
        self.assertEqual(completed({'usable': True, 'reward': {'cap_hit': True}}), 'truncated')
        self.assertEqual(completed({'usable': False, 'reward': {'cap_hit': False}}), 'unusable')
        self.assertEqual(completed({'usable': True, 'reward': {'cap_hit': False}}), 'completed')
