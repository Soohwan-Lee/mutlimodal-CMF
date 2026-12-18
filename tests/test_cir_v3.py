import importlib.util
import unittest

from cmf.adapters.cir_v3 import (
    build_split_cir_triplets,
    compute_verified_facet_similarity,
    modality_balanced_pool_tensor,
    score_cir_triplets,
)
from cmf.evidence import EvidenceCard, UNVERIFIED_MODALITIES


def _mk_card(
    sid: str,
    text: str,
    *,
    join_status: str = "verified_code_match",
    mat1: str = "ABS",
    mtype: str = "단일",
    app: str = "Glossy",
    color: str = "Solid",
    surf: str = "코팅",
    cid: str = "",
) -> EvidenceCard:
    cat, _, seq = sid.partition(":")
    return EvidenceCard(
        specimen_id=sid,
        category=cat,
        sequence=seq,
        name=f"시편-{sid}",
        code=f"CD-{sid}",
        affective_text=text,
        source_file="demo.csv",
        source_row=2,
        catalog_facets={},
        input_join_status=join_status,
        input_facets={
            "소재1": mat1,
            "소재유형": mtype,
            "외관느낌": app,
            "색상유형": color,
            "표면처리": surf,
        },
        missing_fields=(),
        observation_modes=("catalog_text",),
        unverified_modalities=UNVERIFIED_MODALITIES,
        physical_cluster_id=cid or sid,
    )


class CirV3Tests(unittest.TestCase):
    def test_verified_facet_similarity_ignores_tier_c_numbers_and_unverified_joins(self):
        # Identical verified facets, wildly different narrative numbers -> must give identical 1.0 similarity!
        a = _mk_card("가전:001", "연필경도 9H, 광택 95 GU, 거칠기 Ra 0.05um 유광 플라스틱")
        b = _mk_card("가전:002", "연필경도 2B, 광택 3 GU, 거칠기 Ra 18.0um 매트 플라스틱")
        self.assertEqual(compute_verified_facet_similarity(a, b), 1.0)

        # Unverified join must strictly return 0.0
        unv = _mk_card("가전:003", "동일 문장", join_status="missing_in_input")
        self.assertEqual(compute_verified_facet_similarity(a, unv), 0.0)

    def test_split_cir_triplets_have_zero_cross_split_or_target_text_leakage(self):
        cards = {
            "가전:001": _mk_card("가전:001", "트레인전용비밀단어A 차가운 유광 플라스틱 표면", app="Glossy", color="Solid"),
            "가전:002": _mk_card("가전:002", "트레인전용비밀단어B 보송한 러버 무광 플라스틱 표면", app="Rubber-like", color="Pattern"),
            "생활:001": _mk_card("생활:001", "테스트전용비밀단어X 밝은 메탈릭 알루미늄 표면", mat1="Aluminum", app="Metallic", color="Solid"),
            "생활:002": _mk_card("생활:002", "테스트전용비밀단어Y 헤어라인 스톤 무광 알루미늄", mat1="Aluminum", app="Stone-like", color="Pattern", surf="헤어라인"),
        }
        rep = {sid: sid for sid in cards}

        tr_triplets = build_split_cir_triplets(["가전:001", "가전:002"], cards, rep, kind="facet_delta", one_to_one=True)
        self.assertGreaterEqual(len(tr_triplets), 1)
        for t in tr_triplets:
            self.assertIn(t["src_cid"], {"가전:001", "가전:002"})
            self.assertIn(t["tgt_cid"], {"가전:001", "가전:002"})
            self.assertNotIn("EvidenceCard", t["mod_text"])
            self.assertNotIn("트레인전용비밀단어B", t["mod_text"])
            self.assertNotIn("테스트전용비밀단어", t["mod_text"])

        te_triplets = build_split_cir_triplets(["생활:001", "생활:002"], cards, rep, kind="facet_delta", one_to_one=True)
        self.assertGreaterEqual(len(te_triplets), 1)
        for t in te_triplets:
            self.assertIn(t["src_cid"], {"생활:001", "생활:002"})
            self.assertIn(t["tgt_cid"], {"생활:001", "생활:002"})
            self.assertNotIn("테스트전용비밀단어Y", t["mod_text"])

    def test_score_cir_triplets_tracks_anchor_stickiness_and_excludes_anchor(self):
        gallery = {
            "C1": [1.0, 0.0, 0.0],
            "C2": [0.0, 1.0, 0.0],
            "C3": [0.0, 0.0, 1.0],
        }
        triplets = [{"src_cid": "C1", "tgt_cid": "C2", "mod_text": "edit"}]
        # Query mostly stuck on C1 (0.9) with secondary component toward C2 (0.4)
        res = score_cir_triplets(triplets, [[0.9, 0.4, 0.0]], gallery, pool_cids=["C1", "C2", "C3"], dim=3)
        self.assertEqual(res["anchor_top1_stickiness"], 1.0)
        self.assertEqual(res["recall1"], 1.0)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch optional")
    def test_modality_balanced_pool_tensor_prevents_image_token_drowning(self):
        import torch

        # 8 image tokens pointing to [1, 0], 2 post-image text tokens pointing to [0, 1]
        img_tok_id = 999
        input_ids = torch.tensor([[10, 11] + [img_tok_id] * 8 + [21, 22]])
        mask = torch.ones_like(input_ids)
        hidden = torch.zeros((1, 12, 2), dtype=torch.float32)
        hidden[0, 2:10, 0] = 1.0  # image tokens -> x axis
        hidden[0, 10:12, 1] = 1.0  # post-image instruction tokens -> y axis

        pooled = modality_balanced_pool_tensor(torch, hidden, mask, input_ids, img_tok_id, text_weight=0.80)
        # With text_weight=0.80, y component must clearly exceed x component despite 8:2 token count disadvantage!
        self.assertGreater(float(pooled[0, 1].item()), float(pooled[0, 0].item()) * 2.0)


if __name__ == "__main__":
    unittest.main()
