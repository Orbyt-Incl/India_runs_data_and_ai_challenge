"""Scratch: fast offline ranking on cached sample embeddings (no model reload). Temporary."""
import json
import numpy as np
import pandas as pd
from src import features, capability, scoring, reasoning, jd_spec
from src.capability_graph import CAPABILITIES

d = np.load("artifacts/_sample_emb.npz", allow_pickle=True)
ids = list(d["ids"]); ce = d["ce"]; jd = d["jd"]; ae = d["ae"]; names = list(d["names"])
recs = json.load(open("sample_candidates.json"))

feat = features.build_features(records=recs)
kw = capability.build_keyword_capabilities(records=recs)

sims = ce @ ae.T
sem = {"candidate_id": ids}
sdf = pd.DataFrame(sims, columns=[f"sem_{c}" for c in CAPABILITIES])
for col in sdf.columns:
    sem[col] = sdf[col].rank(pct=True).to_numpy()
cap = capability.combine_capabilities(kw, pd.DataFrame(sem))

jd_cos = pd.DataFrame({"candidate_id": ids, "jd_cosine": ce @ jd})
df = jd_cos.merge(feat, on="candidate_id").merge(cap, on="candidate_id")
df = scoring.compute_scores(df)
df = df.sort_values(["score", "candidate_id"], ascending=[False, True]).reset_index(drop=True)
df["rank"] = range(1, len(df) + 1)
df = reasoning.add_reasoning(df)
df["gem"] = (df["capability_fit"] >= 0.5) & (df["ai_core_skill_count"] <= 2)

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 30)
cols = ["rank", "candidate_id", "current_title", "score", "capability_fit",
        "career_evidence", "title_mismatch", "is_consulting_only", "penalty_total"]
print(df[cols].head(15).to_string(index=False))
print("\nflags in top15: title_mismatch=%d consulting_only=%d honeypot=%d" % (
    int(df.head(15).title_mismatch.sum()), int(df.head(15).is_consulting_only.sum()),
    int(df.head(15).is_honeypot.sum())))
