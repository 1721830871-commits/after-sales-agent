import unittest

import train_targeted as training


class TrainingProtocolTest(unittest.TestCase):
    def test_real_assistant_loss_masks_prompt_and_padding_gradients(self):
        result = training.probe_mask(32)
        self.assertEqual(result["active_prediction_positions"], result["manual_expected_positions"])
        self.assertEqual(result["actual_count"], 5)
        self.assertAlmostEqual(result["actual_loss"], result["manual_loss"], places=6)

    def test_preflight_pins_original_checkpoint(self):
        assets = training.preflight(training.ROOT / "train")
        self.assertTrue(assets["metal_active"])
        self.assertEqual(assets["starting_adapter_sha256"]["adapters.safetensors"],
                         "de479657d99d0577fdb87ac24fee6800a1ebc5010a1e0e1b8843dee2a2a3c77b")

    def test_frozen_step_and_total_cap(self):
        settings = training.read(training.CONFIG)
        self.assertEqual(settings["checkpoint"], {"strategy": "fixed_final_optimizer_step", "step": 120})
        self.assertEqual(settings["grad_accumulation_steps"], 1)
        self.assertEqual(settings["total_optimizer_steps_cap"], 150)
        self.assertEqual(settings["wall_seconds_cap"], 1500)


if __name__ == "__main__":
    unittest.main()
