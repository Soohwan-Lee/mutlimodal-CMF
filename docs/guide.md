# A Five-Minute Guide for First-Time Readers

**English · [한국어 (`guide.ko.md`)](guide.ko.md)** · [← Back to README](../README.md)

> **In one sentence:** Designers choose materials with *feeling words* ("calm and premium"). Instead of letting an AI pick for them, this research tool helps people and teams **build judgment criteria they can use themselves**. The research goal is to check whether those criteria **still work after the tool is turned off**.

This page explains the whole project in six pictures, without jargon. Detailed numbers and experimental conditions are in the researcher sections of the [README](../README.md#verified-empirical-results).

---

## 1. The problem

<p align="center"><img src="assets/explain/explain-01-problem-en.svg" alt="The problem: words and materials do not line up" width="100%" /></p>

- When people decide a product's **Color · Material · Finish (CMF)**, they rarely name materials. They use **feeling words**.
- The same sentence makes different people picture different samples.
  - In the 2025 catalog descriptions, the word "texture" is used for **129 samples**, so it barely narrows anything down.
- Teams have it worse. People leave a meeting believing they agree because they used the same word, yet they picked different samples.

## 2. How it works: five steps

<p align="center"><img src="assets/explain/explain-02-how-en.svg" alt="Five steps" width="100%" /></p>

| Steps | What happens | Role in the research |
|---|---|---|
| 1–2 | You enter a sentence and a photo; the AI finds similar real samples | **Foundation**: the search engine. It must work well, but it is not the paper's claim |
| 3–4 | You pick one of two samples, the AI asks back about vague words, and you save the result as criteria | **Main contribution**: thinking support (scaffolding) |
| 5 | You check whether the same criteria hold on unseen samples, without the tool | **What we measure**: transfer |

## 3. Two tracks: one person, and a team

<p align="center"><img src="assets/explain/explain-03-tracks-en.svg" alt="Track A, Track B and the 2×2 diagnosis" width="100%" /></p>

- **Track A (one person):** You **pick first**, and only then does the system reveal the AI's guess.
  - This keeps your own criteria visible instead of anchoring on the AI.
- **Track B (a team):** Members **pick privately and reveal at once**.
  - A 2×2 table then surfaces the case teams miss most: *same word, different samples* (hidden disagreement).
- **How they connect:** Personal briefs feed team discussions, and team edge cases feed back into personal criteria.

## 4. Inside the search engine, in pictures

<p align="center"><img src="assets/explain/explain-04-engine-en.svg" alt="Embeddings, fine-tuning and cited RAG" width="100%" /></p>

- **Embedding:** Text and photos become points on one *meaning map*. Nearby points have similar meanings.
- **Fine-tuning (LoRA):** A small extra training step pulls CMF descriptions closer to their correct photos. It trains only 0.06% of the model.
- **RAG:** When the AI writes an explanation, it may **cite only samples that were actually retrieved**. Without a source, it cannot say it.

## 5. What we know so far

<p align="center"><img src="assets/explain/explain-05-results-en.svg" alt="Four similar-size models before and after fine-tuning" width="100%" /></p>

- We split the samples into five groups and tested five times, each time on 36–38 samples never used in training (5-fold cross-validation). Ranking the correct photo first from its description, **EmbeddingGemma 2 rose from 68.1% to 83.2%**.
- It still works when colour and material words are removed from the description, so it reads the feel words too, not just a few keywords.
- Similar-size alternatives (Korean CLIP, SigLIP 2) **read only the beginning** of long Korean descriptions. They score lower and gain less from tuning.
- **Takeaway:** The search engine is already strong. The research value is therefore in **supporting human judgment**, not in the engine.

> ⚠️ These are **offline results, measured by computer without people**. Scope: 2025 catalog, 182 samples (5-fold). The queries are catalog descriptions rather than newly written human queries, which is a limitation. Citable numbers live only in the research notes' "Verified Results Ledger".

## 6. Where we are and what comes next

<p align="center"><img src="assets/explain/explain-06-roadmap-en.svg" alt="Done, next without people, needs people" width="100%" /></p>

- **Next steps without people** strengthen the "why this design" argument:
  - Simulated users, with features removed one at a time.
  - Deciding when the AI should ask back.
  - Fact-checking the generated explanations.
- The **main claim** ("criteria persist after the tool is off") can only be confirmed by **human pilot studies**. See [`pilot-protocol.md`](pilot-protocol.md).

---

## Glossary

| Term | Plain meaning |
|---|---|
| **CMF** | Color · Material · Finish of a product |
| **Sample (specimen)** | One material swatch. The project uses 182 real samples from the 2025 catalog (after merging duplicates) |
| **Scaffolding** | Support that helps people think for themselves instead of handing them an answer: contrast pairs, clarifying questions, counter-arguments |
| **Transfer** | Can you apply the same criteria to unseen samples after the tool is off? |
| **Embedding** | Text or a photo turned into coordinates on a meaning map |
| **Fine-tuning / LoRA** | Training an existing model a little more on our data. LoRA changes only a tiny part of the model |
| **RAG** | The AI writes explanations grounded in retrieved material. Here it may cite only retrieved sample IDs |
| **R@1 (Recall@1)** | How often the correct answer is ranked first |
| **MRR** | Average of 1/rank of the correct answer. Closer to 1 is better |
| **Unseen samples** | Samples never used in training, kept aside for a fair test |
| **Seeds / 5-run mean** | Five trainings with different randomness, averaged, to rule out a lucky run |
| **p-value** | Chance that a difference is accidental. Smaller (e.g. .002) means less likely to be luck |
| **Blind submission** | Choosing without seeing others' choices |
| **2×2 diagnosis** | Splitting team differences by "same words?" × "same samples?" |
| **Rule-breaker** | An edge-case sample that tests a team rule's boundary |
| **Offline simulation** | An experiment run with simulated users. It does not replace a human study |

## FAQ

- **Does the AI pick materials for me?**
  - No. You pick first, and the AI's guess comes later.
  - The goal is sharper human criteria, not a recommendation.
- **Is the raw data public?**
  - No. Raw data, photos, model weights and session logs live in a private folder outside this repository.
  - This repository holds only code and figures.
- **Why EmbeddingGemma 2?**
  - Among similar-size models, it reads long Korean text fully, handles text and photos together, and has a research-friendly license (Apache 2.0).
  - It also scored best in our comparison (figure 5).
- **When are the human studies?**
  - The protocol is ready (`docs/pilot-protocol.md`). Recruiting participants is the next step.

## Regenerating the figures

All figures are generated by code. The generator uses the standard library only and writes 12 SVGs (Korean and English).

```sh
python3 -m cmf.explainers --svg-dir docs/assets/explain
```
