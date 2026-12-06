<div align="center">

# 📰 Who Gets Disrupted by AI?
### An end-to-end NLP pipeline on AI news: from raw scraped text to industry-level impact insights

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-NER-09A3D5?logo=spacy&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-LDA-8A2BE2)
![Transformers](https://img.shields.io/badge/🤗_Transformers-RoBERTa-FFD21E)
![Notebooks](https://img.shields.io/badge/Notebooks-6-F37626?logo=jupyter&logoColor=white)

</div>

---

## 🎯 Research questions

| # | Question | Answered in |
|---|---|---|
| 1 | **Which industries and companies** are most likely to be impacted by AI? | Topic modeling + entity extraction |
| 2 | **How** will they be impacted (positively or negatively) and through which mechanisms? | Sentiment analysis + technology categories |
| 3 | **What makes AI adoption succeed or fail?** | Adoption success / failure factor analysis |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[("🌐 Raw scraped<br/>AI news")] --> B["<b>01 EDA</b><br/>missing, duplicates,<br/>language, length, noise"]
    B --> C["<b>02 Cleaning</b><br/>dedupe, strip boilerplate,<br/>length filter"]
    C --> D["<b>03 Topic Modeling</b><br/>LDA, K by coherence<br/>+ perplexity"]
    C --> E["<b>04 Entity Extraction</b><br/>spaCy orgs +<br/>AI technology regex"]
    C --> F["<b>05 Sentiment</b><br/>GPT-4o-mini pre-label →<br/>human review → RoBERTa"]
    D --> G["<b>06 Final Analysis</b>"]
    E --> G
    F --> G
    G --> H(["💡 Industry impact,<br/>mechanisms,<br/>adoption factors"])

    style A fill:#eef,stroke:#88a
    style H fill:#efe,stroke:#8a8
    style G fill:#fff3cd,stroke:#c9a227
```

## 🔬 Pipeline step by step

| Step | Notebook | What happens | Key detail |
|---|---|---|---|
| 1️⃣ | [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Profile the raw corpus | ~17.8% of titles duplicated · 100% English · median ~7,600 characters · scraping noise found |
| 2️⃣ | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb) | Build a clean article-level dataset | Remove duplicates, navigation / subscription / copyright text, length outliers |
| 3️⃣ | [`03_topic_modeling_lda.ipynb`](notebooks/03_topic_modeling_lda.ipynb) | Discover themes with LDA | 12 topics, 7 kept after dropping noise topics |
| 4️⃣ | [`04_entity_extraction.ipynb`](notebooks/04_entity_extraction.ipynb) | Find who and what | Organizations via spaCy `en_core_web_lg`; AI technology mechanisms via regex |
| 5️⃣ | [`05_sentiment_analysis.ipynb`](notebooks/05_sentiment_analysis.ipynb) | Sentiment on AI-related sentences | GPT-4o-mini pre-labels, **all reviewed by a human**, then RoBERTa fine-tuning, priority-weighted document scores |
| 6️⃣ | [`06_final_analysis.ipynb`](notebooks/06_final_analysis.ipynb) | Combine and answer the questions | Industry exposure = article volume × sentiment intensity |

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
│   ├── 04_entity_extraction.ipynb    # organizations + AI technology categories
│   ├── 05_sentiment_analysis.ipynb   # RoBERTa sentiment, entity and time views
│   └── 06_final_analysis.ipynb       # final answers and summary dashboard
├── outputs/
│   └── topic_summary.csv             # topic labels, sizes, top words
└── README.md
```

## 🧰 Tech stack

`pandas` · `numpy` · `scikit-learn` · `gensim` · `spaCy` · `Hugging Face Transformers + Datasets` · `matplotlib` · `seaborn`

## 📝 Notes

- Notebooks are saved **with their outputs**, so you can read all results without re-running anything.
- The raw dataset, intermediate parquet files and fine-tuned model weights (about 2.7 GB) are not included.
