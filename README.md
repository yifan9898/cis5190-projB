# CIS 5190 Project B — News Source Classification

Predict whether an article comes from **Fox News** or **NBC News** using only the headline words left in its link after reduction (no domain, section or digits).

## Current results
| Version | val (960 links) | 5-fold CV |
|---|---|---|
| Provided baseline (hashed EmbeddingBag + MLP) | 73.75% | — |
| TF-IDF (word 1–2-grams + char 2–5-grams) + LR, provided data only | 82.50% | 80.8% |
| + scraped data + section reweighting | 86.04% | — |
| + NBC videos | 88.12% | 86.3% |
| + slug-shape meta features | 88.54% | 87.1% |
| + Fox live-news (current submission) | 88.75% | 87.4% |

## Layout
```
src/textnorm.py            URL reduction (matches the official eval's _hide_answers on every link); the single implementation used everywhere
scraping/                  data collection and cleaning
  common.py                rate limiting, retries, resumable crawling
  fox_sitemap.py           Fox: paginated sitemap (articles)
  fox_livenews_cdx.py      Fox live-news: Internet Archive CDX (URLs only)
  nbc_archive.py           NBC: /archive/{articles,videos}/year/month
  build_dataset.py         dedup, time window, leak removal, monthly balancing → scraped_clean.csv
experiments/
  train_linear.py          trains the TF-IDF linear model, exports a torch state_dict, logs to results.csv
  results.csv              log of all experiments
submission/                leaderboard files (model.py, preprocess.py; model.pt is produced by local training)
template/                  course templates, provided baseline and local evaluation script
scripts/                   one-command run scripts
data/                      not in git, see data/README.md
```

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch scikit-learn pandas requests beautifulsoup4

# 1. Data (see data/README.md)
python scraping/fox_sitemap.py --start 2024-01
python scraping/fox_livenews_cdx.py
python scraping/nbc_archive.py --start 2024-01 --end 2025-12
python scraping/nbc_archive.py --kind videos --start 2024-01 --end 2025-12
python scraping/build_dataset.py

# 2. Train + export submission/model.pt + validate with the official eval
bash scripts/run_tfidf.sh --extra data/scraped_clean.csv --section-reweight --name tfidf_meta_lr_livenews
```

## Model
- Features: word 1–2-gram TF-IDF, char 2–5-gram TF-IDF, slug-shape meta features (length, last-word length, first/last word, a stray `s`); each group L2-normalized, hashed into 2^19 buckets
- Classifier: logistic regression (C=3); provided samples weighted ×5, scraped samples reweighted by section to match the provided distribution
- Submission: `EmbeddingBag(2^19, 2, sum)` + bias + idf buffer in a single `nn.Module`; export self-checks agreement with sklearn predictions
