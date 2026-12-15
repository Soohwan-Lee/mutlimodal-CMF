import importlib.util
import unittest

from cmf.adapters.model_zoo import MODEL_REGISTRY, _first_sentence

HAS_TORCH = importlib.util.find_spec("torch") is not None


class ModelZooTests(unittest.TestCase):
    def test_registry_records_license_and_lora_support(self):
        for key, spec in MODEL_REGISTRY.items():
            self.assertIn("/", spec["id"], key)
            self.assertTrue(spec["license"], key)
            self.assertIsInstance(spec["lora"], bool, key)
        self.assertFalse(MODEL_REGISTRY["jina-clip-v2"]["lora"])

    def test_first_sentence_falls_back_to_full_text(self):
        self.assertEqual(_first_sentence("차분한 무광 표면입니다. 손끝이 부드럽습니다."), "차분한 무광 표면입니다")
        self.assertEqual(_first_sentence("짧음"), "짧음")

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_tower_fraction_lora_wraps_only_upper_layers_of_each_stack(self):
        import torch

        from cmf.adapters.model_zoo import inject_tower_fraction_lora

        def stack(n):
            layers = torch.nn.ModuleList()
            for _ in range(n):
                blk = torch.nn.Module()
                blk.self_attn = torch.nn.Module()
                for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    setattr(blk.self_attn, name, torch.nn.Linear(4, 4))
                blk.mlp = torch.nn.Linear(4, 4)
                layers.append(blk)
            enc = torch.nn.Module()
            enc.layers = layers
            return enc

        model = torch.nn.Module()
        model.text_model = torch.nn.Module()
        model.text_model.encoder = stack(8)
        model.vision_model = torch.nn.Module()
        model.vision_model.encoder = stack(4)
        info = inject_tower_fraction_lora(model, torch, fraction=0.25)
        # 8 layers -> last 2, 4 layers -> last 1; 4 projections each; MLPs untouched.
        self.assertEqual(info["modules"], (2 + 1) * 4)
        self.assertEqual(info["stacks"]["text_model.encoder.layers."]["lora_from"], 6)
        self.assertEqual(info["stacks"]["vision_model.encoder.layers."]["lora_from"], 3)
        self.assertFalse(hasattr(model.text_model.encoder.layers[5].self_attn.q_proj, "lora_A"))
        self.assertTrue(hasattr(model.text_model.encoder.layers[6].self_attn.q_proj, "lora_A"))
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable and all("lora_" in n for n in trainable))


if __name__ == "__main__":
    unittest.main()
