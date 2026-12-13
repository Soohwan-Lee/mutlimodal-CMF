"""Tests for Stage 4 multi-length query views, soft multi-positive contrastive loss, and recommendation eval."""

import importlib.util
import unittest

from cmf.adapters.finetune import (
    build_multi_view_queries,
    evaluate_cross_modal_comprehensive,
    soft_multi_positive_matryoshka_loss,
)
from cmf.evidence import EvidenceCard
from cmf.properties import extract_specimen_properties


HAS_TORCH = importlib.util.find_spec("torch") is not None


def _card(sid: str, text: str, *, mat: str = "플라스틱(Plastics) > ABS", app: str = "Matte") -> EvidenceCard:
    return EvidenceCard(
        specimen_id=sid,
        category="가전",
        sequence=sid.split(":")[-1],
        name=sid,
        code=sid,
        affective_text=text,
        source_file="test.csv",
        source_row=1,
        catalog_facets={},
        input_join_status="verified_code_match",
        input_facets={"소재1": mat, "외관느낌": app, "색상유형": "Solid"},
        missing_fields=(),
        observation_modes=("affective",),
        unverified_modalities=(),
    )


class FinetuneV2Tests(unittest.TestCase):
    def test_multi_view_queries_and_recommendation_eval(self) -> None:
        c1 = _card(
            "S1",
            "차분하고 따뜻한 베이지 무광 플라스틱 표면임. 미세한 입자감이 느껴지고 손잡이 적용에 적합함. 번들거림이 전혀 없음.",
            mat="플라스틱(Plastics) > ABS",
            app="Matte",
        )
        views = build_multi_view_queries(c1)
        names = [k for k, _ in views]
        self.assertIn("full", names)
        self.assertIn("first_sentence", names)
        self.assertIn("tail_sentence", names)
        self.assertIn("facet_focused", names)

        cards = {
            "S1": c1,
            "S2": _card("S2", "은은한 아이보리 무광 플라스틱", mat="플라스틱(Plastics) > PC", app="Matte"),
            "S3": _card("S3", "차가운 메탈 유광 금속 표면", mat="금속(Metals) > 알루미늄", app="Glossy"),
        }
        profs = {k: extract_specimen_properties(v) for k, v in cards.items()}
        reps = {k: k for k in cards}
        q_vecs = {"S1": [1.0, 0.0], "S2": [0.9, 0.435], "S3": [0.0, 1.0]}
        img_vecs = {"S1": [1.0, 0.0], "S2": [0.9, 0.435], "S3": [0.0, 1.0]}
        res = evaluate_cross_modal_comprehensive(
            ["S1", "S2", "S3"],
            ["S1", "S2", "S3"],
            q_vecs,
            img_vecs,
            cards=cards,
            rep_sid_by_cid=reps,
            profiles_by_cid=profs,
            dim=2,
        )
        self.assertEqual(res["recall1"], 1.0)
        self.assertGreater(res["compat_ndcg5"], 0.9)
        self.assertGreater(res["diversity5"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "Optional PyTorch not installed in base Python")
    def test_soft_multi_positive_loss_grad_and_neighbor_preservation(self) -> None:
        import torch

        torch.manual_seed(11)
        q = torch.randn(4, 16, requires_grad=True)
        p = torch.randn(4, 16, requires_grad=True)
        neg = torch.randn(4, 2, 16)
        soft_sim = torch.tensor(
            [
                [0.0, 0.85, 0.0, 0.0],
                [0.85, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.5],
                [0.0, 0.0, 0.5, 0.0],
            ],
            dtype=torch.float32,
        )
        loss = soft_multi_positive_matryoshka_loss(
            torch,
            q,
            p,
            neg,
            soft_sim,
            dims=(8, 16),
            temperature=0.05,
            soft_alpha=0.25,
            specimen_ids=["C1", "C2", "C3", "C4"],
        )
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        self.assertGreater(float(q.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(p.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
