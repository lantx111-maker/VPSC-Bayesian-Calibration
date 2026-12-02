"""Separate natural-proposal ESS from the GP normalizer actually qualified."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    path = HERE / 'learning_metrics.csv'
    while True:
        with path.open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) == 1960:
            break
        if not args.wait:
            raise RuntimeError('Wait for the complete1960-row export before normalizer augmentation')
        time.sleep(10)
    before = digest(path)
    natural_count = independent_count = unqualified_count = 0
    final_qualified = 0
    for row in rows:
        noise, seed, epoch = (int(row[k]) for k in ('observation_seed', 'design_seed', 'additional_histories'))
        directory = HERE / 'full' / str(noise) / 'training' / f"{row['strategy']}_{seed}"
        natural_path = directory / f'query_{epoch:02d}_reference_metrics.json'
        natural = json.loads(natural_path.read_text())
        assert abs(float(row['surrogate_IS_ESS']) - natural['surrogate_IS_ess']) < 1e-8
        natural_qualified = bool(natural['KL_reliable'])
        gp_path = directory / f'query_{epoch:02d}_GP_reference/gp_reference_summary.json'
        gp = json.loads(gp_path.read_text()) if gp_path.exists() else None
        independent_qualified = bool(gp and gp['status'] == 'complete' and gp['ESS'] >= 400 and natural['reference_IS_ess'] >= 400)
        row['same_proposal_GP_IS_ESS'] = row['surrogate_IS_ESS']
        row['independent_GP_normalizer_IS_ESS'] = gp['ESS'] if gp else ''
        row['independent_GP_normalizer_qualified'] = independent_qualified
        if natural_qualified:
            kind, source, ess = 'same-native-reference-proposal', natural_path, natural['surrogate_IS_ess']
            natural_count += 1
        elif independent_qualified:
            kind, source, ess = 'independent-GP-only-proposal', gp_path, gp['ESS']
            independent_count += 1
        else:
            kind, source, ess = 'unqualified', None, ''
            unqualified_count += 1
        qualified = natural_qualified or independent_qualified
        assert qualified == (row['KL_forward_reliable'].lower() == 'true'), (noise, seed, epoch, row['strategy'])
        row['qualified_GP_normalizer_IS_ESS'] = ess
        row['GP_normalizer_kind'] = kind
        row['GP_normalizer_source'] = source.relative_to(HERE).as_posix() if source else ''
        row['GP_normalizer_qualified'] = qualified
        if epoch == 48:
            final_qualified += qualified
    assert final_qualified == 40
    assert digest(path) == before, 'Learning data replaced during metadata augmentation'
    temporary = path.with_name('learning_metrics.normalizers.pending.csv')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    definition_path = HERE / 'learning_export_definition.json'
    definition = json.loads(definition_path.read_text())
    definition['ESS_columns'] = {
        'surrogate_IS_ESS': 'Original natural same-native-reference-proposal GP ESS; retained for compatibility, not automatically a qualified GP normalizer.',
        'same_proposal_GP_IS_ESS': 'Explicit alias of surrogate_IS_ESS.',
        'independent_GP_normalizer_IS_ESS': 'ESS of the separately frozen GP-only validation population when present, including unqualified populations.',
        'qualified_GP_normalizer_IS_ESS': 'ESS of the GP normalization actually used for a qualified forward-KL/global-moment result: natural if it qualifies, otherwise the separately qualified GP-only population.',
        'GP_normalizer_kind/source/qualified': 'Selected normalization measure, case-relative source record, and unchanged qualification status.',
        'independent_GP_normalizer_qualified': 'Whether the independently fitted GP-only integration itself meets its qualification criteria.'}
    atomic_json(definition_path, definition)
    receipt = {'status': 'complete', 'rows': len(rows), 'native_calls': 0, 'GP_metrics_recomputed': False,
        'natural_qualified_rows': natural_count, 'independent_normalizer_selected_rows': independent_count,
        'unqualified_rows': unqualified_count, 'final_budget_qualified': final_qualified,
        'CSV_before_augmentation_sha256': before, 'CSV_augmented_sha256': digest(path),
        'definition_sha256': digest(definition_path), 'augmenter_sha256': digest(__file__),
        'scientific_values_changed': False}
    atomic_json(HERE / 'learning_normalizer_column_audit.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
