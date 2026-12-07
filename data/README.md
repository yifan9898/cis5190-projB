# data/

Data files are not in git. Regenerate them with the steps below (from the project root, with `.venv` active).

| File | Source |
|---|---|
| `url_train.csv` | Provided by the course (Proj B Template on Drive), 4,800 rows, single `url` column |
| `train_split.csv` / `val_split.csv` | Stratified 80/20 split of `url_train.csv` by label, `random_state=42` |
| `raw/fox/articles_*.csv` | `python scraping/fox_sitemap.py --start 2024-01` |
| `raw/fox/livenews_cdx.csv` | `python scraping/fox_livenews_cdx.py` (Internet Archive CDX, URLs only) |
| `raw/nbc/*.csv` | `python scraping/nbc_archive.py --start 2024-01 --end 2025-12` |
| `raw/nbc_video/*.csv` | `python scraping/nbc_archive.py --kind videos --start 2024-01 --end 2025-12` |
| `scraped_clean.csv` / `combined_train.csv` / `dataset_report.txt` | `python scraping/build_dataset.py` |

Split code:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("data/url_train.csv")
df["label"] = df.url.str.contains("foxnews").map({True: "FoxNews", False: "NBC"})
tr, va = train_test_split(df, test_size=0.2, random_state=42, stratify=df.label)
tr[["url"]].to_csv("data/train_split.csv", index=False)
va[["url"]].to_csv("data/val_split.csv", index=False)
```
