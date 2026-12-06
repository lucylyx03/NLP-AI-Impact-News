"""Recompute the headline results from sent_sentence.parquet (sentence-level RoBERTa predictions).

Company-level sentiment is deliberately not computed here: the NER output still contains boilerplate "organizations"
(Data Analytics, Air Stations, RSS, ...) so company rankings would not be trustworthy.

Same logic as notebooks 05 and 06; writes small CSVs to outputs/.
    python scripts/compute_results.py path/to/sent_sentence.parquet
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "outputs"
s = pd.read_parquet(src)
s["date"] = pd.to_datetime(s["date"], errors="coerce")
s["quarter"] = s["date"].dt.to_period("Q").astype(str)

# 1) topic x technology mechanism (notebook 05, section 10)
t = s.assign(tech=s["tech_list"].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])).explode("tech")
t = t[t["tech"].notna() & (t["tech"] != "") & t["topic_label"].notna()]
mech = t.groupby(["topic_label", "tech"]).agg(avg_positive=("prob_positive", "mean"), avg_negative=("prob_negative", "mean"),
                                              n_sentences=("sentence", "count")).reset_index()
mech["sentiment_gap"] = mech["avg_positive"] - mech["avg_negative"]
mech.round(4).to_csv(out / "results_topic_mechanism.csv", index=False)

# 2) adoption success / failure signals (notebook 06, section 5.1; code copied as is)
SUCCESS = {"Clear ROI / cost savings": [r"cost saving", r"return on investment", r"roi", r"cost reduction"],
           "Human-AI collaboration": [r"human.in.the.loop", r"augment", r"copilot", r"ai.assisted"],
           "Productivity / efficiency": [r"productiv", r"efficien", r"faster", r"accelerat"],
           "Regulatory compliance": [r"complian", r"regulation", r"certified", r"approved"],
           "Data quality / governance": [r"data quality", r"data governance", r"clean data", r"reliable data"]}
FAILURE = {"Job displacement concerns": [r"layoff", r"job loss", r"replac", r"workforce reduction"],
           "Privacy / surveillance": [r"privacy", r"surveillance", r"data breach", r"personal data"],
           "Bias / fairness issues": [r"bias", r"discriminat", r"unfair", r"inequit"],
           "Regulatory uncertainty": [r"regulat", r"ban", r"lawsuit", r"restrict"],
           "Hallucination / reliability": [r"hallucin", r"error", r"unreliable", r"misinformation"]}


def rate(df, d):
    return pd.DataFrame([{"factor": k, "rate": df["sentence"].str.contains(re.compile("|".join(v), re.I), regex=True).mean()}
                         for k, v in d.items()]).sort_values("rate", ascending=False)


a = rate(s[s["pred_label"] == "positive"], SUCCESS).assign(kind="success")
b = rate(s[s["pred_label"] == "negative"], FAILURE).assign(kind="failure")
pd.concat([a, b]).round(4).to_csv(out / "results_adoption_factors.csv", index=False)

# 3) quarterly sentiment (all AI-impact sentences)
q = s.groupby("quarter").agg(avg_positive=("prob_positive", "mean"), avg_negative=("prob_negative", "mean"),
                             n_sentences=("sentence", "count")).reset_index()
q["net_sentiment"] = q["avg_positive"] - q["avg_negative"]
q.round(4).to_csv(out / "results_quarterly_sentiment.csv", index=False)

print("done", len(s))
