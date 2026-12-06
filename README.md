# What Does AI News Say About Who Gets Disrupted? An NLP Pipeline

NLP final project. I analyse a web-scraped corpus of English AI news articles to answer three questions:

1. **Which industries and companies are most likely to be impacted by AI?**
2. **How will they be impacted (positively or negatively) and through which mechanisms?**
3. **What makes AI adoption succeed or fail?**

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 1 | [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Missing values, duplicates (about 17.8% of titles repeat), language (100% English), time range, length outliers (median about 7,600 characters), scraping noise |
| 2 | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb) | De-duplication, removal of navigation / subscription / copyright boilerplate, length filtering |
| 3 | [`03_topic_modeling_lda.ipynb`](notebooks/03_topic_modeling_lda.ipynb) | LDA with K chosen by coherence and perplexity; 12 topics, 7 kept as real industry topics after filtering noise topics |
| 4 | [`04_entity_extraction.ipynb`](notebooks/04_entity_extraction.ipynb) | Organizations with spaCy NER (`en_core_web_lg`); AI technology categories with regex keyword matching |
| 5 | [`05_sentiment_analysis.ipynb`](notebooks/05_sentiment_analysis.ipynb) | Sentence-level sentiment on AI-related sentences: GPT-4o-mini pre-labels, human review, RoBERTa fine-tuning, priority-weighted document scores, topic / entity / time views |
| 6 | [`06_final_analysis.ipynb`](notebooks/06_final_analysis.ipynb) | Combines everything to answer the three questions |

## Industry topics kept after noise filtering

Enterprise AI & Cloud Services, Generative AI & Big Tech, Consumer Tech & AI Applications, AI Policy & Regulation,
AI Investment & Financial Markets, Healthcare & Education Research, Industry Automation & Robotics.
Five other LDA topics were scraping noise (stock screener pages, cookie and date fragments, regional press
fragments) and were dropped. See [`outputs/topic_summary.csv`](outputs/topic_summary.csv).

## Tools

Python, pandas, scikit-learn, gensim / LDA, spaCy, Hugging Face Transformers and Datasets (RoBERTa), matplotlib / seaborn.

## Notes

- Notebooks are saved with their outputs, so you can read the results without re-running anything.
- The raw dataset, intermediate parquet files and the fine-tuned model weights (about 2.7 GB in total) are not in this repo.
