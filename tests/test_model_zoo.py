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

    def test_group_folds_are_disjoint_stratified_and_cover_everything(self):
        from cmf.adapters.model_zoo import build_group_folds, fold_split

        cids = [f"c{i:03d}" for i in range(182)]
        cat = {c: ("가전", "뷰티", "생활")[i % 3] for i, c in enumerate(cids)}
        folds = build_group_folds(cids, cat, k=5)
        self.assertEqual(sorted(c for f in folds for c in f), cids)
        self.assertTrue(all(36 <= len(f) <= 38 for f in folds))
        for f in folds:
            counts = [sum(cat[c] == k for c in f) for k in ("가전", "뷰티", "생활")]
            self.assertLessEqual(max(counts) - min(counts), 2)
        for i in range(5):
            sp = fold_split(folds, i)
            self.assertEqual(len(sp["train"]) + len(sp["val"]) + len(sp["test"]), 182)
            self.assertFalse(set(sp["train"]) & set(sp["test"]))
            self.assertEqual(sp["val"], folds[(i + 1) % 5])
        self.assertEqual(build_group_folds(cids, cat, k=5), folds)  # deterministic

    def test_lexical_probe_variants_split_color_material_words(self):
        from cmf.adapters.model_zoo import lexical_probe_variants

        v = lexical_probe_variants("차분한 화이트 플라스틱 표면에 은은한 펄이 감도는 느낌입니다.")
        self.assertEqual(sorted(v["color_material_only"].split()), ["펄", "플라스틱", "화이트"])
        self.assertNotIn("화이트", v["masked"])
        self.assertIn("표면", v["masked"])  # no accidental masking of 면 in 표면
        self.assertEqual(lexical_probe_variants("부드럽고 차분한 느낌")["color_material_only"], "소재")

    def test_hierarchical_bootstrap_and_holm(self):
        from cmf.adapters.model_zoo import hierarchical_bootstrap, holm_adjust

        a = [[0.2, 0.4, 0.6, 0.8]]
        b = [[0.7, 0.9, 1.1, 1.3], [0.7, 0.9, 1.1, 1.3]]
        r = hierarchical_bootstrap(a, b, n_resamples=300)
        self.assertEqual(r["delta_mean"], 0.5)
        self.assertEqual((r["ci95_low"], r["ci95_high"]), (0.5, 0.5))
        self.assertEqual(r["seeds"], [1, 2])
        self.assertEqual(holm_adjust({"a": 0.01, "b": 0.02}), {"a": 0.02, "b": 0.02})

    def test_kfold_summary_pools_seed_means_and_compares_models(self):
        from cmf.adapters.model_zoo import summarize_kfold

        folds = [["a", "b"], ["c", "d"]]
        def cells(rr):
            return {"rr_full_fold": rr, "rr_full_182": rr}
        rep = {
            "folds": folds,
            "seeds": [1, 2],
            "models": {
                "eg2": {
                    "frozen": {"0": cells({"a": 0.5, "b": 0.5}), "1": cells({"c": 0.5, "d": 0.5})},
                    "lora": {f"{i}/{s}": cells({c: 1.0 for c in folds[i]}) for i in range(2) for s in (1, 2)},
                },
                "other": {
                    "frozen": {"0": cells({"a": 0.2, "b": 0.2}), "1": cells({"c": 0.2, "d": 0.2})},
                    "lora": {"0/1": cells({"a": 0.3, "b": 0.3})},
                },
            },
        }
        s = summarize_kfold(rep, bootstrap=200)
        eg = s["pools"]["fold"]["eg2"]
        self.assertEqual(eg["frozen"]["mrr"], 0.5)
        self.assertEqual(eg["lora"]["mrr"], 1.0)
        self.assertEqual(eg["lora"]["r1_mean_over_seeds"], 1.0)
        self.assertEqual(s["pools"]["fold"]["other"]["lora_partial_cells"], 1)
        self.assertEqual(s["model_vs_model"]["fold"], {})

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
