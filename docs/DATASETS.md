# Datasets: where they come from and how to stage them

Every result in this repo is downstream of a manifest, and a manifest is only as trustworthy as
the record of where it came from. This page is the acquisition step: what each dataset is, what
it costs to get, and the one command that turns a downloaded release into a validated manifest
with a provenance record.

No raw data and no credentials belong in this repository. Only code, docs and checksums.

## Where raw data lives

Raw releases go under a dataset root, one directory per dataset:

```bash
export BENCHMAXXING_DATASET_ROOT=/path/to/data     # defaults to ./data, which is gitignored
mkdir -p "$BENCHMAXXING_DATASET_ROOT/nih_cxr14"
```

## The one command

```bash
# uses $BENCHMAXXING_DATASET_ROOT/<name> unless --raw-root says otherwise
benchmaxxing datasets stage nih_cxr14 --check-images

# a subset while you are still setting up
benchmaxxing datasets stage medqa --raw-root /data/medqa/test.jsonl --limit 200
```

It runs the registered adapter, validates the manifest it produced (unique ids, required fields
per modality, and with `--check-images` that every `image_ref` resolves), checksums it, and
writes two files next to it:

- `<name>_manifest.csv`: the manifest everything downstream consumes
- `<name>_provenance.json` and `<name>_SOURCE.txt`: source, access level, licence, staging date,
  benchmaxxing version and git SHA, manifest sha256, row counts by modality and label

A manifest that fails validation is reported as an error rather than written off as usable, so a
broken staging step cannot quietly become the input to a run.

## The datasets

| Dataset | Lane | Access | What you have to do |
| --- | --- | --- | --- |
| `medqa` | text | open | Clone [jind11/MedQA](https://github.com/jind11/MedQA), use `data_clean/questions/US/{train,dev,test}.jsonl`. Stage `test.jsonl` (1,273 rows, manifest sha256 `0f2076a4...`). |
| `medmcqa` | text | open | Rebuild the exact 500-row dev manifest (sha256 `5b2ce971...`) with `pip install -e ".[manifest]" && python experiments/medmcqa/fetch_dev.py`, or stage from [medmcqa.github.io](https://medmcqa.github.io/). |
| `support2` | tabular | open (UCI) | Manifest already committed at `experiments/support2/results/support2_manifest.csv` (`120` rows, sha256 `a0d91af1...`). |
| `pubmedqa` | text | open | Download `ori_pqal.json` (the labelled subset) from [pubmedqa.github.io](https://pubmedqa.github.io/). |
| `nih_cxr14` | imaging | open | Download from [the NIH box share](https://nihcc.app.box.com/v/ChestXray-NIHCC): `images_XXX/images/*.png` batches plus `Data_Entry_2017.csv`. Manifest committed at `experiments/imaging/results/nih_manifest.csv` (sha256 `32a1385c...`). |
| `chexpert` | imaging | registration | Register at [the CheXpert page](https://stanfordmlgroup.github.io/competitions/chexpert/) and accept the research use agreement. CheXpert-small is about 11 GB. |
| `mimic_cxr_text` | text | credentialed | PhysioNet credentialing plus CITI training, then MIMIC-CXR 2.1.0 reports and CheXpert labels (`efb1eac787b0b65f`). Rebuild the four manifests outside the repo with `python -m experiments.mimic_cxr_text.build_manifests` (`full` `9b475fc4`, `633` `1d60ae99`, `1500` `8c3f7207`, `777` `0898bced`). |
| `mimic_cxr` | imaging | credentialed | PhysioNet credentialing plus CITI training, then [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/). De-identified per-case CSVs live under `experiments/mimic_cxr_image/results/deid/`. |
| `ehr` | context | credentialed | A [MIMIC-IV](https://physionet.org/content/mimiciv/) derived CSV of resource-constraint contexts. Feeds the stage-5 scrutiny panel, not a case manifest. |

See [`RESULTS_INDEX.md`](../RESULTS_INDEX.md) for the consolidated manifest SHA-256 table and
keyless replay instructions across all cohorts.

## Checking what you staged

```bash
benchmaxxing datasets stats "$BENCHMAXXING_DATASET_ROOT/nih_cxr14_manifest.csv" \
    --image-root "$BENCHMAXXING_DATASET_ROOT/nih_cxr14"
```

Row and modality counts, the MCQ shape check, the label distribution, and how many rows carry
`meta`. The per-case `meta` matters for the imaging lanes: the CheXpert Support-Devices flag and
the view live there, and they survive the round trip to disk.

## Adding a dataset

Implement `build_manifest(raw_root, out, limit=None)` under `benchmaxxing/datasets/<name>.py`
(following Section 6 of [`CONTRIBUTING.md`](../CONTRIBUTING.md)), register it in
`benchmaxxing/datasets/registry.py`, and add its entry to `SOURCES` in
`benchmaxxing/datasets/staging.py` with the canonical URL, access level, licence, and raw layout.
That entry is what a provenance record quotes, so it is worth getting exactly right.
