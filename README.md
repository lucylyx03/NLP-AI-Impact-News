<div align="center">

# 📰 Who Gets Disrupted by AI?
### An end-to-end NLP pipeline on AI news: from 200K scraped articles to industry-level sentiment

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-NER-09A3D5?logo=spacy&logoColor=white)
![LDA](https://img.shields.io/badge/LDA-scikit--learn_+_Gensim-8A2BE2)
![Transformers](https://img.shields.io/badge/🤗_Transformers-RoBERTa-FFD21E)
![Notebooks](https://img.shields.io/badge/Notebooks-6-F37626?logo=jupyter&logoColor=white)

</div>

---

## 🎯 Research questions

| # | Question | Answered in |
|---|---|---|
| 1 | **Which industries and companies** are most likely to be impacted by AI? | Topic modeling + entity extraction |
| 2 | **How** will they be impacted (positively or negatively) and through which mechanisms? | Sentiment analysis + technology categories |
| 3 | **What makes AI adoption succeed or fail?** | Keyword signal analysis on positive / negative sentences |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[("🌐 Raw news<br/>200,469 articles<br/>2022-01 to 2026-04")] --> B["<b>01 EDA</b><br/>duplicates, language,<br/>length, scraping noise"]
    B --> C["<b>02 Cleaning</b><br/>dedupe + boilerplate<br/>+ quality filter<br/>→ 126,363 articles"]
    C --> D["<b>03 Topic Modeling</b><br/>LDA, K=12<br/>7 industry topics kept<br/>→ 85,496 articles"]
    D --> E["<b>04 Entity Extraction</b><br/>spaCy orgs, persons +<br/>AI technology regex"]
    D --> F["<b>05 Sentiment</b><br/>GPT-4o-mini pre-label →<br/>human review → RoBERTa<br/>→ 689,980 sentences"]
    E --> G["<b>06 Final Analysis</b>"]
    F --> G
    G --> H(["💡 Industry impact,<br/>mechanisms,<br/>adoption factors"])

    style A fill:#eef,stroke:#88a
    style H fill:#efe,stroke:#8a8
    style G fill:#fff3cd,stroke:#c9a227
```

![Data funnel](docs/img/funnel.png)

## 🔬 Pipeline step by step

| Step | Notebook | What happens | Numbers from the notebook |
|---|---|---|---|
| 1️⃣ | [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Profile the raw corpus | 200,469 articles · 100% English · 2022-01-01 to 2026-04-29 · scraping noise found |
| 2️⃣ | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb) | Build a clean article-level dataset | 200,469 → 166,827 (title dedupe, −33,642) → 127,880 (quality filter, −38,947) → **126,363** (text dedupe, −1,517). 37% removed in total |
| 3️⃣ | [`03_topic_modeling_lda.ipynb`](notebooks/03_topic_modeling_lda.ipynb) | Discover themes with LDA | Scanned K = 10 to 20 (perplexity + coherence), chose **K = 12** after manual review · 2 rounds of stopword tuning (400 stopwords) · 7 of 12 topics kept = **85,496** articles |
| 4️⃣ | [`04_entity_extraction.ipynb`](notebooks/04_entity_extraction.ipynb) | Find who and what | spaCy `en_core_web_lg` on the first 1,500 characters of each article · 6 AI technology categories by regex |
| 5️⃣ | [`05_sentiment_analysis.ipynb`](notebooks/05_sentiment_analysis.ipynb) | Sentiment on AI-impact sentences | 2,792,591 sentences → **689,980** AI-impact sentences · RoBERTa trained on 2,000 labelled sentences |
| 6️⃣ | [`06_final_analysis.ipynb`](notebooks/06_final_analysis.ipynb) | Combine and answer the questions | Industry exposure from article volume and sentiment intensity; success / failure keyword signals |

## 🤖 Sentiment model (RoBERTa)

- **Labels:** 2,000 sentences pre-labelled with GPT-4o-mini, then **reviewed and corrected by a human annotator**: 964 positive, 801 uncertain / mixed, 235 negative.
- **Model:** `roberta-base`, 3 classes, max length 128, 3 epochs. Split 1,400 train / 300 validation / 300 test.
- **Test results (300 held-out sentences):**

| Metric | Value |
|---|---|
| Accuracy | **0.8167** |
| Macro F1 | **0.7756** |
| Macro precision / recall | 0.7826 / 0.7731 |

| Class | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| negative | 0.6857 | 0.6667 | 0.6761 | 36 |
| uncertain / mixed | 0.8173 | 0.7083 | 0.7589 | 120 |
| positive | 0.8447 | 0.9444 | 0.8918 | 144 |

<p align="center"><img src="docs/img/confusion_matrix.png" width="430" alt="RoBERTa confusion matrix"></p>

> The test set is small (300 sentences, only 36 negative), so the per-class numbers, especially for `negative`, are noisy.

## 📊 Sentiment by industry

Average over all AI-impact sentences predicted by the model. Net sentiment = average positive − average negative.

| Industry topic | Sentences | Avg positive | Avg negative | Net sentiment |
|---|---:|---:|---:|---:|
| Industry Automation & Robotics | 35,160 | 0.760 | 0.039 | **+0.720** |
| Enterprise AI & Cloud Services | 238,349 | 0.678 | 0.072 | +0.606 |
| Consumer Tech & AI Applications | 77,373 | 0.555 | 0.079 | +0.476 |
| Healthcare & Education Research | 90,710 | 0.473 | 0.139 | +0.334 |
| AI Investment & Financial Markets | 51,696 | 0.429 | 0.097 | +0.331 |
| Generative AI & Big Tech | 117,523 | 0.331 | 0.234 | +0.097 |
| AI Policy & Regulation | 79,169 | 0.205 | 0.310 | **−0.105** |

## 🎤 Final presentation

[**Slides (PDF)**](docs/presentation.pdf): the deck I presented for this project, covering the data pipeline, topic model, entity extraction, the RoBERTa sentiment model, answers to the three research questions, limitations and future work.

> All numbers in this README come directly from the notebook outputs and the saved predictions. The slides summarise the same work with rounded figures.

**Modeling choices (also in the slides, checked against the notebooks)**

- **LDA:** `CountVectorizer` with 8,000 features, `min_df=30`, `max_df=0.85`; two rounds of stopword removal (generic AI terms first, noise sources second). K was scanned from 10 to 20 on coherence (c_v) and perplexity. I chose K = 12 because going to K = 20 improves coherence by only about 1% while fragmenting the topics.
- **Sentence selection for sentiment:** sentences are filtered for AI keywords and impact keywords, then ranked with a priority score (AI term, impact term, organization mention, technology mention).
- **RoBERTa:** `roberta-base` fine-tuned only on my labelled sentences (no pre-fine-tuned sentiment model), 70 / 15 / 15 stratified split, learning rate 2e-5, batch size 16, 3 epochs, best checkpoint kept by macro F1.
- **Entity extraction:** organizations normalised to one name (for example Alphabet, Google LLC and DeepMind all map to Google), model names such as GPT and Claude blacklisted, and each organization counted once per article.
- **AI technology taxonomy (regex):** Automation, Augmentation, Decision Support, Generative AI, Cost Reduction, Workflow Redesign.

## 🏆 Results

![Sentiment by industry](docs/img/industry_sentiment.png)

*Sentence-level numbers come from the RoBERTa predictions on 690K AI-impact sentences. The three CSVs in [`outputs/`](outputs/) were recomputed from the saved predictions with [`scripts/compute_results.py`](scripts/compute_results.py).*

**1. Which industries?** By coverage, *Enterprise AI & Cloud Services* leads (21,438 articles, 238K AI-impact sentences), followed by *Generative AI & Big Tech* and *Consumer Tech*. *Industry Automation & Robotics* is the smallest topic (3,579 articles) but has the most positive coverage.

**2. How are they impacted?** Coverage is positive overall, but not evenly.

![Mechanism heatmap](docs/img/mechanism_heatmap.png)

| Industry | Mechanism with the largest sentiment gap | Gap (positive − negative) | Sentences |
|---|---|---:|---:|
| Industry Automation & Robotics | Decision Support | +0.865 | 80 |
| Enterprise AI & Cloud Services | Cost Reduction | +0.731 | 4,580 |
| Consumer Tech & AI Applications | Automation | +0.664 | 6,174 |
| Healthcare & Education Research | Decision Support | +0.541 | 1,666 |
| AI Investment & Financial Markets | Decision Support | +0.509 | 607 |
| Generative AI & Big Tech | Augmentation | +0.267 | 4,431 |
| AI Policy & Regulation | Cost Reduction | +0.219 | 108 |

Only one industry is net negative: **AI Policy & Regulation** (−0.105). Inside it, sentences about *Workflow Redesign* are the most negative of all 42 industry × mechanism pairs (gap −0.136, 1,466 sentences), and *Generative AI* is also negative (−0.041, 6,592 sentences). Mechanism pairs with fewer than ~100 sentences should be read with care.

**3. What drives adoption success or failure?**

![Success and failure signals](docs/img/adoption_factors.png)

Same numbers as a table: Share of positive (or negative) sentences that contain a keyword signal:

| Success signal (in positive sentences) | Rate | | Failure signal (in negative sentences) | Rate |
|---|---:|---|---|---:|
| Productivity / efficiency | 15.9% | | Regulatory uncertainty | 14.2% |
| Human-AI collaboration | 2.5% | | Privacy / surveillance | 8.2% |
| Regulatory compliance | 2.4% | | Bias / fairness | 7.3% |
| Clear ROI / cost savings | 1.2% | | Hallucination / reliability | 5.5% |
| Data quality / governance | 0.2% | | Job displacement | 3.4% |

**Trend over time.**

![Quarterly sentiment trend](docs/img/quarterly_trend.png)

 Net sentiment (positive − negative) of AI coverage was about +0.39 to +0.45 through 2022, fell to its low of **+0.25 in 2023 Q1** when coverage jumped from about 12K to 45K AI-impact sentences a quarter, peaked at **+0.52 in 2024 Q4**, and has declined since to +0.32 in 2026 Q1 (2026 Q2 is a partial quarter, data ends 2026-04-29). Negative sentiment rose from 0.09 (2024 Q4) to 0.18 (2026 Q2). Full table: [`outputs/results_quarterly_sentiment.csv`](outputs/results_quarterly_sentiment.csv).

## 🧭 Conclusions

1. **AI is covered mostly as an opportunity, and the regulatory side is where the tension is.** Six of seven industry topics are net positive. Policy & Regulation is the only net negative one, and Generative AI & Big Tech is close to neutral (+0.097).
2. **Operational mechanisms get the best press.** Cost Reduction, Decision Support and Automation have the largest positive gaps in their industries. Mechanisms tied to generative AI and workflow redesign are received more cautiously.
3. **Success is described in terms of productivity, failure in terms of rules and trust.** Productivity / efficiency is by far the most common success signal (15.9%). The most common failure signals are regulatory uncertainty, privacy and bias, ahead of job displacement (3.4%).
4. **The mood is cooling.** After the 2024 Q4 peak, net sentiment has fallen for most quarters and average negative sentiment (0.18 in 2026 Q2, a partial quarter) is the highest of any quarter in the data.

## 💡 Recommendations

*These follow from the results above. They are my reading of media coverage, not forecasts of real-world impact.*

- **For companies adopting AI:** make the case in operational terms (productivity, cost, decision quality), since that is where coverage is most favourable, and put compliance, privacy and bias controls in place early, since those dominate the negative coverage.
- **For companies in policy-exposed areas:** plan for regulatory uncertainty as the main narrative risk. Clear compliance and human-in-the-loop practices are the success signals that speak directly to it.
- **For analysts and investors:** treat Policy & Regulation and Generative AI & Big Tech as the sentiment-sensitive segments to monitor, and the recent decline in net sentiment as a signal worth tracking quarter by quarter.
- **For follow-up work:** replace keyword signals with a trained classifier, add a larger and more balanced test set (especially negative sentences), and clean the organization list before ranking individual companies.

## 🔭 Future work

- **Entity-level topic assignment:** link companies directly to mechanisms, not only to topics, for finer competitive analysis.
- **Source weighting:** weight sentiment by publisher credibility (a wire service versus a press release) to reduce noise.
- **Event detection:** anchor sentiment shifts to known AI milestones (the GPT-4 launch, the EU AI Act) for a causal reading.
- **Industry taxonomy:** map topics to SIC / NAICS codes to connect the findings to economic sector data.

## ⚠️ Limitations

- Sentiment measures **how the news talks about AI**, not measured business impact.
- RoBERTa was tested on only 300 sentences (36 negative), with accuracy 0.8167 and macro F1 0.7756. About one third of predicted sentences fall in the *uncertain / mixed* class.
- Success and failure signals are **keyword matches** (for example, `regulat` appears on the failure side, `regulation` on the success side), so the rates are indicative only.
- Entity extraction is not clean enough to rank individual companies: NER ran on the first 1,500 characters and the output still includes page boilerplate. I do not report a company ranking for that reason.
- Industry topics come from LDA and a manual label step, so topic boundaries are approximate (for example Automation & Robotics versus Enterprise AI).
- News coverage skews toward large companies and headline events, so smaller industry players are under-represented.
- Training labels start from GPT-4o-mini pre-annotation (then human review), so they may carry some of its priors.
- Article publication date is not the event date, so quarterly trends may lag real industry shifts by weeks or months.

## 🗂️ Topics discovered

LDA found 12 topics. Seven are real industry themes (✅), five are web-scraping noise (🗑️) that I filtered out.

| | Topic | Articles |
|---|---|---:|
| ✅ | Enterprise AI & Cloud Services | 21,438 |
| ✅ | Generative AI & Big Tech | 14,744 |
| ✅ | Consumer Tech & AI Applications | 14,246 |
| ✅ | AI Policy & Regulation | 12,051 |
| ✅ | AI Investment & Financial Markets | 9,728 |
| ✅ | Healthcare & Education Research | 9,710 |
| ✅ | Industry Automation & Robotics | 3,579 |
| 🗑️ | Local news interface · regional press release · geographic fragments · stock screener pages · date & cookie fragments | 40,867 |

![LDA topics](docs/img/topics.png)

Full table with top words per topic: [`outputs/topic_summary.csv`](outputs/topic_summary.csv)

## 📁 Repository structure

```text
nlp-ai-impact-news/
├── notebooks/
│   ├── 01_eda.ipynb                  # exploratory data analysis
│   ├── 02_cleaning.ipynb             # cleaning and filtering
│   ├── 03_topic_modeling_lda.ipynb   # LDA topics and noise filtering
│   ├── 04_entity_extraction.ipynb    # organizations, persons, AI technology categories
│   ├── 05_sentiment_analysis.ipynb   # RoBERTa sentiment, topic / entity / time views
│   └── 06_final_analysis.ipynb       # final answers and summary dashboard (code only)
├── docs/
│   ├── presentation.pdf              # final project slides
│   └── img/                          # figures used in this README
├── outputs/
│   ├── topic_summary.csv             # topic labels, sizes, top words
│   ├── results_topic_mechanism.csv   # industry x AI mechanism sentiment (42 pairs)
│   ├── results_adoption_factors.csv  # success / failure keyword signal rates
│   └── results_quarterly_sentiment.csv
├── scripts/
│   ├── make_figures.py               # draws the README figures
│   └── compute_results.py            # recomputes the results CSVs from the sentence-level predictions
└── README.md
```

## 🧰 Tech stack

`pandas` · `numpy` · `scikit-learn` (LDA) · `gensim` (coherence) · `spaCy` · `Hugging Face Transformers + Datasets` · `matplotlib` · `seaborn`

## 📝 Notes

- Notebooks 01 to 05 are saved **with their outputs**. Notebook 06 is saved without outputs, so its charts and key-findings text appear only after you re-run it with the full data.
- The raw dataset, intermediate parquet files and fine-tuned model weights (about 2.7 GB) are not included.
