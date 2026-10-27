"""
Audit dataset grouping and Pipeline-A split behaviour for all wave-1 keys.

Loads each dataset, simulates RamanBench's target-value-based grouping, and
cross-checks against realized splits from results/prep_none/seed_{0,1,2}.

Outputs a CSV row per dataset key with grouping diagnostics.

Usage:
    python scripts/audit_dataset_grouping.py \
        --config-regression configs/datasets/regression_all.json \
        --config-classification configs/datasets/classification_all.json \
        --output-csv literature/datasets/consolidated_protocols.csv \
        --results-dir results/prep_none

Requires:
  - raman_data library (via raman-bench pin)
  - configs/dataset_metadata.json
  - results/prep_none/seed_{0,1,2}/stats/<key>_<model>.json
"""

import json
import os
import sys
import csv
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


def infer_group_ids_from_targets(targets):
    """
    Replicate RamanBench's grouping inference logic.

    Args:
        targets: 2D array of shape (n_samples, n_targets) or (n_samples,)

    Returns:
        group_ids array or None if no groups found
    """
    if targets.ndim == 1:
        targets_2d = targets.reshape(-1, 1)
    else:
        targets_2d = targets

    n = len(targets_2d)
    group_ids = np.arange(n)

    key_to_rows = defaultdict(list)
    for i, row in enumerate(targets_2d):
        # Collect non-zero values as the grouping key
        nonzero = tuple(v for v in row if v != 0)
        if not nonzero:
            continue
        key_to_rows[nonzero].append(i)

    found_real_group = False
    for rows in key_to_rows.values():
        if len(rows) > 1:
            found_real_group = True
            shared_id = rows[0]
            for i in rows[1:]:
                group_ids[i] = shared_id

    return group_ids if found_real_group else None


def load_dataset_info(dataset_key):
    """
    Load metadata and sample data for a dataset key.

    Returns:
        dict with keys: dataset_key, task_type, loader_name, n_samples, n_features,
                       n_targets, sample_counts (dict from results), loader_group_ids_present
    """
    try:
        # Import raman-data
        from raman_data.datasets import get_dataset_info, load_dataset

        # Get metadata
        info = get_dataset_info(dataset_key)

        # Load dataset
        try:
            dataset = load_dataset(dataset_key, cache_dir=os.path.expanduser("~/.cache/raman-data"))
        except Exception as e:
            logger.warning(f"{dataset_key}: could not load dataset: {e}")
            return None

        n_targets = len(dataset.target_names) if hasattr(dataset, 'target_names') else 1

        # Check if loader emits _group_id column
        loader_group_ids_present = False
        try:
            df = dataset.to_dataframe(target_idx=0)
            loader_group_ids_present = '_group_id' in df.columns
        except Exception as e:
            logger.debug(f"{dataset_key}: could not check for _group_id column: {e}")

        return {
            'dataset_key': dataset_key,
            'task_type': info.task_type,
            'loader_name': info.loader,
            'is_grouped_metadata': info.is_grouped,
            'n_samples': len(dataset.targets) if hasattr(dataset, 'targets') else 0,
            'n_features': dataset.X.shape[1] if hasattr(dataset, 'X') else 0,
            'n_targets': n_targets,
            'loader_group_ids_present': loader_group_ids_present,
            'dataset_obj': dataset
        }
    except Exception as e:
        logger.error(f"{dataset_key}: {e}")
        return None


def simulate_pipeline_a_grouping(dataset_obj, task_type):
    """
    Simulate RamanBench Pipeline A's grouping logic.

    Returns:
        dict with: pipelineA_groups_inferred (bool), pipelineA_n_groups (int),
                   grouping_fell_back (bool)
    """
    if task_type == 'classification':
        return {
            'pipelineA_grouping_method': 'n/a (classification)',
            'pipelineA_n_groups': None,
            'grouping_fell_back': None,
            'groups_inferred': False
        }

    try:
        # Get all targets as a 2D array
        targets = np.asarray(dataset_obj.targets, dtype=float)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)

        # Simulate grouping inference
        group_ids = infer_group_ids_from_targets(targets)

        if group_ids is None:
            # Inference found no groups; Pipeline A falls back to random split
            return {
                'pipelineA_grouping_method': 'fell_back_to_random',
                'pipelineA_n_groups': 0,
                'grouping_fell_back': True,
                'groups_inferred': False
            }
        else:
            n_groups = len(np.unique(group_ids))
            return {
                'pipelineA_grouping_method': 'grouped_by_target_value',
                'pipelineA_n_groups': n_groups,
                'grouping_fell_back': False,
                'groups_inferred': True
            }
    except Exception as e:
        logger.warning(f"could not simulate grouping: {e}")
        return {
            'pipelineA_grouping_method': 'error',
            'pipelineA_n_groups': None,
            'grouping_fell_back': None,
            'groups_inferred': False
        }


def load_realized_splits(dataset_key, results_dir='results/prep_none', models=None):
    """
    Load n_train_samples and n_test_samples from results JSON stats files.

    Returns:
        dict with keys: seed_0_train, seed_0_test, seed_1_train, seed_1_test, seed_2_train, seed_2_test
    """
    if models is None:
        models = ['PLS', 'RIDGE', 'KNN']

    splits = {}
    for seed in [0, 1, 2]:
        seed_dir = os.path.join(results_dir, f'seed_{seed}', 'stats')
        if not os.path.isdir(seed_dir):
            logger.debug(f"{dataset_key} seed_{seed}: stats dir not found")
            continue

        # Find any stats file for this dataset
        found = False
        for model in models:
            pattern = f"{dataset_key}_*_{model}.json"
            for fname in os.listdir(seed_dir):
                if fname.startswith(f"{dataset_key}_") and fname.endswith(f"_{model}.json"):
                    try:
                        with open(os.path.join(seed_dir, fname)) as f:
                            stats = json.load(f)
                            splits[f'seed_{seed}_train'] = stats.get('n_train_samples')
                            splits[f'seed_{seed}_test'] = stats.get('n_test_samples')
                            found = True
                            break
                    except Exception as e:
                        logger.debug(f"{dataset_key} {fname}: {e}")
            if found:
                break

    return splits


def assess_leakage_risk(task_type, pipelineA_method, loader_group_ids, metadata_is_grouped, realized_splits):
    """
    Assess leakage risk based on dataset properties and split behavior.

    Returns:
        leakage_risk: 'none' | 'low' | 'moderate' | 'high'
        risk_reason: string
    """
    # Classification: Pipeline A never applies grouping
    if task_type == 'classification':
        if metadata_is_grouped or metadata_is_grouped is None:
            return 'high', 'classification_never_grouped'
        else:
            return 'none', 'classification_no_grouping_expected'

    # Regression: assess based on grouping behavior
    if pipelineA_method == 'fell_back_to_random':
        if metadata_is_grouped:
            return 'high', 'marked_grouped_but_inference_failed'
        else:
            return 'low', 'target_values_do_not_match'

    if pipelineA_method == 'grouped_by_target_value':
        if loader_group_ids:
            return 'low', 'groups_inferred_and_loader_has_group_ids'
        else:
            return 'moderate', 'groups_inferred_from_targets_only'

    return 'unknown', 'unknown_error'


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-regression', type=str, required=True,
                        help='Path to regression dataset config JSON')
    parser.add_argument('--config-classification', type=str, required=True,
                        help='Path to classification dataset config JSON')
    parser.add_argument('--output-csv', type=str, required=True,
                        help='Output CSV file path')
    parser.add_argument('--results-dir', type=str, default='results/prep_none',
                        help='Results directory with seed_*/stats subdirs')
    parser.add_argument('--dataset-metadata', type=str, default='configs/dataset_metadata.json',
                        help='Path to dataset_metadata.json')

    args = parser.parse_args()

    # Load dataset keys
    dataset_keys = []

    for config_path in [args.config_regression, args.config_classification]:
        if os.path.isfile(config_path):
            with open(config_path) as f:
                keys = json.load(f)
                dataset_keys.extend(keys)
                logger.info(f"Loaded {len(keys)} keys from {config_path}")

    if not dataset_keys:
        logger.error("No dataset keys found")
        return 1

    # Load metadata
    metadata = {}
    if os.path.isfile(args.dataset_metadata):
        with open(args.dataset_metadata) as f:
            metadata = json.load(f)

    # Audit each key
    rows = []
    for i, key in enumerate(dataset_keys):
        logger.info(f"[{i+1}/{len(dataset_keys)}] Auditing {key}...")

        # Load dataset
        info = load_dataset_info(key)
        if info is None:
            logger.warning(f"{key}: skipped (could not load)")
            continue

        # Get metadata
        meta = metadata.get(key, {})

        # Simulate grouping
        grouping = simulate_pipeline_a_grouping(info['dataset_obj'], info['task_type'])

        # Load realized splits
        splits = load_realized_splits(key, args.results_dir)

        # Assess leakage risk
        leakage_risk, risk_reason = assess_leakage_risk(
            info['task_type'],
            grouping['pipelineA_grouping_method'],
            info['loader_group_ids_present'],
            info['is_grouped_metadata'],
            splits
        )

        # Build row
        row = {
            'dataset_key': key,
            'task_type': info['task_type'],
            'loader_name': info['loader_name'],
            'n_samples': info['n_samples'],
            'n_features': info['n_features'],
            'n_targets': info['n_targets'],
            'loader_is_grouped': info['is_grouped_metadata'],
            'loader_group_ids_present': info['loader_group_ids_present'],
            'pipelineA_grouping_method': grouping['pipelineA_grouping_method'],
            'pipelineA_n_groups': grouping['pipelineA_n_groups'],
            'seed_0_train': splits.get('seed_0_train'),
            'seed_0_test': splits.get('seed_0_test'),
            'seed_1_train': splits.get('seed_1_train'),
            'seed_1_test': splits.get('seed_1_test'),
            'seed_2_train': splits.get('seed_2_train'),
            'seed_2_test': splits.get('seed_2_test'),
            'leakage_risk': leakage_risk,
            'risk_reason': risk_reason,
        }

        rows.append(row)

    # Write CSV
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(args.output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        logger.info(f"Wrote {len(rows)} rows to {args.output_csv}")
        return 0
    else:
        logger.error("No rows to write")
        return 1


if __name__ == '__main__':
    sys.exit(main())
