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

## 🔬 Pipeline step by step

| Step | Notebook | What happens | Numbers from the notebook |
|---|---|---|---|
| 1️⃣ | [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Profile the raw corpus | 200,469 articles · 100% English · 2022-01-01 to 2026-04-29 · scraping noise found |
| 2️⃣ | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb) | Build a clean article-level dataset | 200,469 → 166,827 (title dedupe, −33,642) → 127,880 (quality filter, −38,947) → **126,363** (text dedupe, −1,517). 37% removed in total |
| 3️⃣ | [`03_topic_modeling_lda.ipynb`](notebooks/03_topic_modeling_lda.ipynb) | Discover themes with LDA | Scanned K = 10 to 20 (perplexity + coherence), chose **K = 12** after manual review · 2 rounds of stopword tuning (400 stopwords) · 7 of 12 topics kept = **85,496** articles |
| 4️⃣ | [`04_entity_extraction.ipynb`](notebooks/04_entity_extraction.ipynb) | Find who and what | spaCy `en_core_web_lg` on the first 500 characters of each article · 6 AI technology categories by regex |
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
├── outputs/
│   └── topic_summary.csv             # topic labels, sizes, top words
└── README.md
```

## 🧰 Tech stack

`pandas` · `numpy` · `scikit-learn` (LDA) · `gensim` (coherence) · `spaCy` · `Hugging Face Transformers + Datasets` · `matplotlib` · `seaborn`

## 📝 Notes

- Notebooks 01 to 05 are saved **with their outputs**. Notebook 06 is saved without outputs, so its charts and key-findings text appear only after you re-run it with the full data.
- The raw dataset, intermediate parquet files and fine-tuned model weights (about 2.7 GB) are not included.
