"""Tests for Stage 1 LoRA checkpoint loader, token/material helpers, majority baselines, and twin splitting."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from cmf.adapters.audit_v2 import (
    extract_first_sentence,
    extract_material_family,
    split_twin_recovery,
    summarize_facet_majority_vs_knn,
)
from cmf.evidence import EvidenceCard
from cmf.workbook import VerifiedImageRef


HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_card(
    sid: str,
    *,
    cluster_id: str,
    material: str,
    appearance: str,
    sha256: str,
) -> EvidenceCard:
    return EvidenceCard(
        specimen_id=sid,
        category="가전",
        sequence=sid.split(":")[-1],
        name=sid,
        code=sid,
        affective_text="첫 번째 문장입니다. 두 번째 상세 설명입니다.",
        source_file="test.csv",
        source_row=1,
        catalog_facets={},
        input_join_status="verified",
        input_facets={
            "소재유형": "단일소재",
            "소재1": material,
            "외관느낌": appearance,
            "색상유형": "Solid",
        },
        missing_fields=(),
        observation_modes=("affective", "image"),
        unverified_modalities=(),
        image_ref=VerifiedImageRef(
            specimen_id=sid,
            target="xl/media/img.png",
            mime="image/png",
            sha256=sha256,
            size_bytes=128,
            workbook_name="wb.xlsx",
        ),
        physical_cluster_id=cluster_id,
    )


class Stage1AuditTests(unittest.TestCase):
    def test_first_sentence_and_material_family_helpers(self) -> None:
        self.assertEqual(
            extract_first_sentence("은은한 무광 금속 표면임. 손에 닿을 때 서늘함."),
            "은은한 무광 금속 표면임",
        )
        self.assertEqual(
            extract_material_family("플라스틱(Plastics) > 열가소성 플라스틱 > ABS"),
            "플라스틱(Plastics)",
        )
        self.assertEqual(extract_material_family("-"), "")

    def test_majority_baseline_and_twin_split(self) -> None:
        cards = {
            "A1": _make_card("A1", cluster_id="C1", material="플라스틱 > ABS", appearance="Matte", sha256="sha_identical"),
            "A2": _make_card("A2", cluster_id="C1", material="플라스틱 > ABS", appearance="Matte", sha256="sha_identical"),
            "B1": _make_card("B1", cluster_id="C2", material="플라스틱 > PC", appearance="Glossy", sha256="sha_b1"),
            "B2": _make_card("B2", cluster_id="C2", material="플라스틱 > PC", appearance="Glossy", sha256="sha_b2"),
            "C1": _make_card("C1", cluster_id="C3", material="금속 > 알루미늄", appearance="Metallic", sha256="sha_c1"),
            "D1": _make_card("D1", cluster_id="C4", material="플라스틱 > PP", appearance="Matte", sha256="sha_d1"),
            "E1": _make_card("E1", cluster_id="C5", material="금속 > SUS", appearance="Metallic", sha256="sha_e1"),
        }
        vectors = {
            "A1": [1.0, 0.0, 0.0],
            "A2": [1.0, 0.0, 0.0],
            "B1": [0.0, 1.0, 0.0],
            "B2": [0.0, 0.9, 0.435],
            "C1": [0.0, 0.0, 1.0],
            "D1": [0.95, 0.31, 0.0],
            "E1": [0.0, 0.05, 0.998],
        }
        rep_sids = ["A1", "B1", "C1", "D1", "E1"]
        knn = summarize_facet_majority_vs_knn(cards, rep_sids, vectors, facets=("소재1_대분류", "소재유형"))
        self.assertAlmostEqual(knn["facets"]["소재1_대분류"]["majority_baseline"], 0.6, places=4)
        self.assertAlmostEqual(knn["facets"]["소재유형"]["majority_baseline"], 1.0, places=4)
        self.assertAlmostEqual(knn["facets"]["소재1_대분류"]["top1"], 1.0, places=4)
        self.assertTrue(knn["facets"]["소재1_대분류"]["beats_majority"])
        self.assertFalse(knn["facets"]["소재유형"]["beats_majority"])

        twins = split_twin_recovery(cards, vectors)
        self.assertEqual(twins["identical_photo_pairs"]["pairs"], 1)
        self.assertEqual(twins["different_photo_pairs"]["pairs"], 1)
        self.assertEqual(twins["identical_photo_pairs"]["top1"], 1.0)
        self.assertEqual(twins["combined"]["pairs"], 2)

    @unittest.skipUnless(HAS_TORCH, "Optional PyTorch not installed in base Python")
    def test_universal_lora_checkpoint_loader_roundtrip(self) -> None:
        import torch
        from cmf.adapters.finetune import inject_lora_layers, load_lora_checkpoint

        nn = torch.nn
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 8)).to(dtype=torch.bfloat16)
        replaced = inject_lora_layers(model, torch, target_substrings=("0", "2"), rank=2, alpha=4.0, dropout=0.0)
        self.assertEqual(replaced, 2)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.fill_(0.05)

        x = torch.randn(3, 8, dtype=torch.bfloat16)
        with torch.no_grad():
            expected_out = model(x)

        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "test_lora.pt"
            torch.save({"model_id": "toy", "rank": 2, "alpha": 4.0, "state_dict": sd}, ckpt)

            fresh = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 8)).to(dtype=torch.bfloat16)
            # Copy frozen base weights identically, then apply LoRA checkpoint from keys alone
            fresh[0].load_state_dict(model[0].base.state_dict())
            fresh[2].load_state_dict(model[2].base.state_dict())
            summary = load_lora_checkpoint(fresh, torch, ckpt, dropout=0.0, trainable=False)
            self.assertEqual(summary["modules_loaded"], 2)
            self.assertEqual(summary["tensor_count"], 4)
            self.assertEqual(summary["finite_tensors"], 4)
            self.assertEqual(summary["nonzero_tensors"], 4)
            with torch.no_grad():
                actual_out = fresh(x)
            self.assertTrue(torch.allclose(expected_out.float(), actual_out.float(), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
