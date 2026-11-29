# Data guide

The results use the **64,000-customer Hillstrom randomized email challenge**. Targeting uses a 14,915-customer holdout in the men’s-email and no-email arms. The CI and Docker pathways use a synthetic randomized experiment.

The Hillstrom CSV is fetched from a public mirror of the original challenge into ignored `data/raw/`. There is no bundled raw data. Check the original challenge and Criteo data-provider terms before reuse. The code is MIT licensed.

Run `DATA_SOURCE=fixture make all` for an offline sample. After `make setup EXTRAS=dev,benchmark`, run `PYTHONPATH=src .venv/bin/python scripts/criteo.py` for the optional Criteo sample.

[MineThatData email challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
