# Metadata

| File | Content |
|---|---|
| `audit_labels.csv` | Frozen exposure-proxy label of each audited (candidate, dataset) pair: 137 datasets, 1 = leaked. Row order matters: splits are generated from it. |
| `window_manifest.json` | Arrow shard and SHA-256 of the windows used for each audited dataset. |
| `chronos_datasets_names.txt` | Names behind the Chronos and TiRex labels. |
| `timesfm_data.txt` | Names behind the TimesFM labels. |

Labels are proxies derived from public documentation, not verified training
membership. The rules are in `tsfmaudit/labels.py`; `tests/test_audit.py` checks
that they reproduce the table. Moirai-1 is the exception: its rule needs a local
LOTSA copy (`LOTSA_DATA_ROOT`) and is not covered by the tests.
