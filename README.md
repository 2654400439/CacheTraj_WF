# CacheTraj

This repository contains the research implementation of **CacheTraj**, a cache-time trajectory framework for robust website fingerprinting under browser-cache effects.

The code is organized around four components:

- **CTSC validation**: compare real waiting revisits with Cache-Time Snapshot Cloning (CTSC) revisits.
- **Feature preparation**: convert packet captures and browser cache logs into portable derived features.
- **Trajectory modeling**: train a DF-style traffic encoder and classify held-out cache intervals by nearest cache-time trajectory.
- **Semantic gallery fusion**: serialize anonymized cache logs into cache-behavior summaries and rerank trajectory candidates using an offline semantic gallery.

## Repository Layout

```text
CacheTraj_WF/
  collection/
    collect_cache_traces.py
    example_sites/sites_small.csv
  configs/
    example_experiment.json
  scripts/
    prepare_features.py
    train_cachetraj.py
    fuse_semantic_gallery.py
    validate_ctsc.py
  src/cachetraj/
    data.py
    models.py
    trajectory.py
    semantics.py
    ctsc_validation.py
  requirements.txt
```

## Data Availability

The scripts in this repository are ready to run on derived feature files. The
complete processed feature files required to reproduce the paper results are
being organized and will be released with a download link in this README. Until
then, users can run the collection and feature-preparation pipeline on their own
site lists, or use the small example site list for smoke testing.

## Expected Feature Format

The training scripts expect a feature directory containing:

```text
features/
  metadata.csv
  sequences_int16.npz
  semantic_summary.csv            # optional structured cache semantics
  semantic_embeddings.jsonl       # optional LLM embeddings
```

`metadata.csv` should include at least:

```text
sample_id,category,condition,domain,interval,interval_seconds,split
```

`sequences_int16.npz` should include:

```text
sequences: int16 array [N, L], signed packet lengths
sample_id: sample ids aligned with metadata.csv
```

Domains can be anonymized before feature release. The semantic serialization
functions remove domains and URL paths by default and retain only resource type
and cache behavior.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Collect a small CTSC smoke dataset:

```bash
python collection/collect_cache_traces.py \
  --sites-csv collection/example_sites/sites_small.csv \
  --output-dir data/collection_smoke \
  --group smoke \
  --chromedriver /path/to/chromedriver \
  --chrome-binary /path/to/chrome \
  --faketime-lib /usr/local/lib/faketime/libfaketime.so.1 \
  --intervals 5,3600,86400 \
  --no-tcpdump
```

Train a trajectory model:

```bash
python scripts/train_cachetraj.py \
  --feature-dir /path/to/features \
  --output-dir runs/cachetraj_mid \
  --experiment top \
  --seen-intervals 5s,1h,10d \
  --eval-intervals 30s,1m,5m,30m,6h,1d,5d \
  --epochs 80
```

Fuse a semantic gallery:

```bash
python scripts/fuse_semantic_gallery.py \
  --trajectory-candidates runs/cachetraj_mid/trajectory_candidates.csv \
  --semantic-scores runs/cachetraj_mid/semantic_scores.csv \
  --output-dir runs/cachetraj_mid_fusion \
  --lambda-weight 1.0
```

`semantic_scores.csv` is an offline gallery output with columns
`sample_id,candidate_site,semantic_score`. It can be produced from structured
cache statistics or LLM embeddings, as long as the victim-side query input used
by the final classifier remains traffic only.

Validate CTSC consistency:

```bash
python scripts/validate_ctsc.py \
  --real-metrics real_waiting_metrics.csv \
  --ctsc-metrics ctsc_metrics.csv \
  --output ctsc_consistency_summary.csv
```

## Semantic Embeddings

The paper uses an offline cache-semantic gallery. At inference time, the victim-side input remains traffic only. If using an external embedding service, provide the API key through an environment variable outside the repository. Do not commit API keys, provider logs, prompts containing domains, or raw URLs.

## Usage Notes

- The collection script records Chrome performance logs and packet captures.
- The feature-preparation script converts raw traces into signed packet-length
  sequences and anonymized cache summaries.
- The trajectory script trains the traffic encoder and writes top-k trajectory
  candidates for semantic reranking.
- The semantic fusion script assumes semantic compatibility scores have already
  been computed offline.

## Citation

The citation information will be added after the paper review process.
