# Redrob — Intelligent Candidate Discovery & Ranking

Team **Orbyt** · Redrob Hackathon

Ranks the top 100 of 100,000 candidates for the *Senior AI Engineer — Founding Team* JD by
reasoning about **inferred capabilities and hireability**, not keyword overlap. The system is
built to surface "hidden gems" (people who *built* recommendation/ranking/retrieval systems at
product companies without listing the buzzwords) and to resist the dataset's traps
(keyword-stuffers, consulting-only careers, job-hoppers, CV/speech-only profiles, and ~80
impossible "honeypot" profiles).

## How it works

Two phases. **Precompute** is offline and unlimited; **ranking** is CPU-only, offline, < 5 min.

```
precompute.py  ──>  artifacts/                    rank.py  ──>  submission.csv
  jd_requirements.json                              FAISS shortlist (100k -> 1500)
  features.parquet  (+ honeypot flags)              Recruiter Intelligence Score
  capability_scores.parquet                         honeypot hard-filter
  candidate_embeddings.faiss                        top-100 + factual reasoning
  id_index.parquet, jd_embedding.npy                validate
  embedding_model/  (local; no network at rank)
```

**Key idea — capability inference from career evidence.** Capability keywords (retrieval,
ranking, recommendation, embeddings, evaluation, production ML, …) are matched against
*career-history descriptions* — what the candidate actually did — **not** the skills list, which
stuffer traps pack with AI tokens. A `CAPABILITY_ANCHORS` semantic layer (CPU sentence-transformer)
adds keyword-free credit. See `src/capability_graph.py`.

**Recruiter Intelligence Score** (`src/scoring.py`) blends capability fit, career evidence
(product-company credit *gated* on real capability), availability (behavioral signals), recruiter
demand, and experience fit, minus soft penalties (job-hopping, consulting-only, research-only,
CV/speech-only, title mismatch, location/notice). Honeypots (`src/honeypot.py`) are the **only**
hard filter.

## Reproduce

```bash
pip install -r requirements.txt

# Phase 1 — build artifacts (needs network ONCE to download the embedding model; then offline)
python precompute.py --candidates ./candidates.jsonl

# Phase 2 — produce the submission (CPU only, no network, < 5 min)
python rank.py --candidates ./candidates.jsonl --out ./submission.csv --validate
```

`rank.py` reads only the precomputed artifacts (keyed by `candidate_id`) plus the local embedding
model, so it makes no network calls. The committed `artifacts/` let Stage-3 reproduction run the
ranking step directly.

## Evaluate (proxy — no public ground truth)

```bash
python -m eval.proxy_eval --submission submission.csv
```

Reports proxy NDCG@10/50, MAP, P@10 and runs **trap regression checks** (0 honeypots in top-100,
keyword-stuffers suppressed, product-experience dominance, hidden gems surfaced).

## Demo (sandbox)

```bash
python app.py            # Gradio UI; upload a <=100 candidate JSON/JSONL sample
```

Deployable to HuggingFace Spaces / Streamlit Cloud / Replit (commit `app.py`, `requirements.txt`,
`src/`, and `artifacts/embedding_model/`).

## Layout

```
precompute.py  rank.py  app.py
src/   config, data_io, jd_spec, capability_graph, capability, features,
       honeypot, embeddings, retrieval, scoring, reasoning, enrich_llm (optional)
eval/  proxy_eval.py
artifacts/  (generated)
validate_submission.py   (provided format validator)
```

## Notes
- **AI tool use:** Claude (Claude Code) was used for design and authoring. No candidate data is
  sent to any hosted LLM at rank time. The optional `src/enrich_llm.py` enrichment runs offline
  in precompute and is disabled by default.
- `candidates.jsonl` is git-ignored (465 MB).
