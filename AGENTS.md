# Repository Guidelines

## Communication & Cross-Platform Environment

- Communicate with the user in Korean; keep repository instructions and engineering docs concise.
- Code and private research docs share the same relative layout under the user's home Desktop on both **macOS** (`~/Desktop/...`) and **Windows** (`%USERPROFILE%\Desktop\...`):
  - Code repo: `<HOME>/Desktop/github/mutlimodal-CMF` (preserve the historical `mutlimodal-CMF` spelling).
  - Research docs (private Obsidian vault): `<HOME>/Desktop/soohwan/10 Project/13 RESEARCH-PRIVATE/13.0 Future Preparing Research/multimodal-CMF`.
  - Prior quantitative analysis references (read-only context): `<HOME>/Desktop/soohwan/10 Project/14 INDUSTRY/Smart CMF Project` and `<HOME>/Desktop/github/smartCMF-quantitative`.
- Use OS-appropriate shell syntax (PowerShell 5.1 on Windows, zsh/bash on macOS) and never hardcode OS-specific absolute paths in scripts or instructions.

## Iterative Development & Git Workflow

- Plan code improvements step by step into bounded, verifiable stages before editing.
- Commit each completed stage separately using explicit file staging and clear commit messages so rolling back a mistaken step stays easy.
- After completing each stage, review the previous stage and refine until code quality, correctness, and UX measurably improve.
- Before pushing, run one more full end-to-end review of the entire diff alongside relevant tests, typechecks, and builds; push without `--force` and verify the remote head.
- Never commit secrets, `.env*`, proprietary CMF specimen datasets/images, participant PII, model caches, or private Obsidian note bodies into this public repository.

## Research Documentation (Obsidian)

Project proposals, literature reviews, system designs, evaluation plans, and build logs live in the private Obsidian folder `multimodal-CMF` (path above). Edit vault notes freely, and never commit or push inside the Obsidian vault (its Git plugin manages sync).

- Entry point: start at `CMF00 - Overview.md` and follow the folder-local `AGENTS.md`.
- Folder layout:
  - `0 CMF - Shared Domain` — dataset schema, empirical foundation, multimodal CMF ontology
  - `A CMF-Ind` — Track A (개인 감성언어 스캐폴딩 & 정렬 에이전트 증강): `0 Ind - Proposal`, `1 Ind - Related Work`, `2 Ind - System Design`, `3 Ind - Evaluation`, `4 Ind - Implementation`
  - `B CMF-Grp` — Track B (디자이너 그룹 감성 정렬 & 협업 추천): `0 Grp - Proposal`, `1 Grp - Related Work`, `2 Grp - System Design`, `3 Grp - Evaluation`, `4 Grp - Implementation`
  - `9 CMF - Archive` — byte-preserved superseded notes (`YYYY-MM/`) & archive index
- Versioning: `<PREFIX> - Title (Ver.MAJOR.MINOR.PATCH · YYMMDD)` (`CMF`, `Ind`, `Grp`). Archive superseded notes under `9 CMF - Archive/YYYY-MM` before replacing, and keep `CMF00 - Overview.md` filename stable.

## Project Scope & Two Research Tracks

- **Target venues:** **ACM UIST**, **ACM CHI**, or **ACM TOCHI**, grounded in both HCI and AI/IR/RecSys literature.
- **Foundation:** Existing multimodal CMF specimen dataset combining specimen images, physical/material properties, and Korean affective language.
- **Track A (`CMF-Ind` — Individual Scaffolding & Aligned Agent Augmentation):** Interactive comparative/sensory scaffolding and user-aligned multi-agent cohort augmentation ("빙의형 정렬 에이전트 증강") to bridge the single-user affective articulation bottleneck while preserving designer agency.
- **Track B (`CMF-Grp` — Group Affective Alignment & Collaborative Recommendation):** Detecting lexical illusions (false agreement) and stylistic divergence (false disagreement), grounding design teams through diagnostic contrast specimens as boundary objects, and producing pluralistic, minority-preserving multimodal recommendations.
- **Claim hygiene:** Always separate verified prior findings, user ideas, design proposals, and implemented behavior; never fabricate citations, metrics, or verification results.
