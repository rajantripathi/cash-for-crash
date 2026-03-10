# Insurer Training Data Mapping

Use this mapping layer when exporting historical insurer claims into the
training corpus consumed by `train_model.py`.

## Goal

Produce a claim-centric JSON array named `training_claims.json` with one object
per claim, shaped like the graph-builder input used throughout the repo.

The recommended workflow is:

1. Extract a joined insurer claim export from the warehouse.
2. Map it with `scripts/build_training_corpus.py`.
3. Store the processed output on VM or cluster shared storage.
4. Train the GNN from that processed artifact, not from raw warehouse dumps.

## Expected Input

The mapper expects a denormalized export where claim, driver, vehicle, location,
vendor, witness, and label columns are already joined or nested under one claim.

Supported input formats:

- `.json`
- `.jsonl`
- `.csv`

If the export contains repeated rows per claim because of one-to-many joins, the
mapper groups by `claim_id` and aggregates witnesses across rows.

## Example Command

```bash
python scripts/build_training_corpus.py \
  --input data/raw/insurer_joined_claims.json \
  --mapping-config context/insurer_mapping_config.example.json \
  --output data/processed/training_claims.json \
  --summary-output data/processed/training_claims_summary.json
```

## Mapping Configuration

Use `context/insurer_mapping_config.example.json` as the starting point.

Important sections:

- `field_map`: maps source columns or nested paths into target training fields
- `claim_type_map`: normalizes insurer claim codes to repo enums
- `status_map`: normalizes workflow statuses to repo enums
- `pii_tokenize_fields`: tokenizes sensitive fields before the final artifact is written
- `labels`: derives `fraud_label`, `label_source`, and `label_confidence`
- `witness_list_field` or `witness_field_map`: controls witness extraction

## Output Guarantees

The mapper enforces:

- required top-level fields for training compatibility
- enum normalization for `claim_type` and `status`
- exclusion of ambiguous unlabeled claims by default
- consistent grouping of repeated joined rows into one claim record
- tokenization of configured sensitive fields

## Label Strategy

Priority order:

1. confirmed fraud
2. SIU-confirmed or weak positive rules
3. weak negative rules for clean mature claims
4. exclude ambiguous records

The output includes:

- `fraud_label`
- `label_source`
- `label_confidence`

## Storage Rule

Do not train directly from raw insurer extracts on the VM.

Store only the processed artifact on the VM or cluster, for example:

- `/scratch/$USER/ghost-network/data/processed/training_claims.json`

Optionally store:

- `/scratch/$USER/ghost-network/data/processed/training_claims_summary.json`
