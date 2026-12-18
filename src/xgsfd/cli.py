"""Explicit command-line entry points; default operations never fit a classifier."""
import argparse
import json
from pathlib import Path
import numpy as np
from .io import read, external_root, sha256, REPOSITORY, contained
from .model import predict, contrast
from .signal import native_psd
from .selection import select_all
from .metrics import score


def select(args):
    root = external_root(args.external_root)
    result = select_all(read(root / 'construction/validation_catalog.json'))
    expected = read(REPOSITORY / 'manifests/selection.json')
    for dataset, row in result['selections'].items():
        assert row['id'] == expected['datasets'][dataset]['id']
        assert row['equation_sha256'] == expected['datasets'][dataset]['equation_sha256']
    return result


def infer(args):
    root = external_root(args.external_root)
    directory = root / 'models' / args.dataset
    equation, settings = read(directory / 'equation.json'), read(directory / 'settings.json')
    waveforms = args.waveforms or directory / 'example_waveforms.npz'
    channels = [j for j, bounds in enumerate(equation['channel_intervals']) if bounds]
    with np.load(waveforms, allow_pickle=False) as data:
        psd = {j: native_psd(data[f'wave_{j}'], settings) for j in channels}
    phi, scores, p = predict(psd, equation)
    return dict(dataset=args.dataset, predicted_class=equation['classes'][int(p.argmax())],
                probabilities=p.tolist(), scores=scores.tolist(), measurements=phi.tolist(),
                predicted_vs_runnerup=contrast(phi, equation))


def evaluate(args):
    root = external_root(args.external_root)
    selection = read(REPOSITORY / 'manifests/selection.json')['datasets']
    report = {}
    for dataset in ([args.dataset] if args.dataset else selection):
        equation_path = root / 'models' / dataset / 'equation.json'
        equation = read(equation_path)
        assert sha256(equation_path) == selection[dataset]['equation_sha256']
        with np.load(root / 'results/predictions' / dataset / f'{args.role}.npz', allow_pickle=False) as data:
            saved, labels = data['probabilities'], data['labels']
            if args.native:
                from .data import Dataset
                store = Dataset(root, dataset, args.role)
                assert data['sample_ids'].tolist() == [r['sample_id'] for r in store.samples]
                actual = np.stack([predict(store.psd(i), equation)[2] for i in range(len(store))])
                error = float(np.max(np.abs(saved - actual)))
                if error > 1e-10:
                    raise ValueError(f'{dataset}: native replay error {error}')
                if not np.array_equal(saved.argmax(axis=1), actual.argmax(axis=1)):
                    raise ValueError(f'{dataset}: native replay changed predicted classes')
            else:
                actual, error = saved, None
            report[dataset] = dict(**score(labels, actual), native_probability_max_error=error,
                                   equation_sha256=selection[dataset]['equation_sha256'])
    return report


def verify(args):
    root = external_root(args.external_root)
    sealed = read(REPOSITORY / 'manifests/release-integrity.json')
    checked = 0
    for name, expected in sealed.items():
        if sha256(contained(REPOSITORY, name)) != expected:
            raise ValueError(f'Integrity mismatch: {name}')
        checked += 1
    result = select(args)
    adopted = read(REPOSITORY / 'manifests/selection.json')['datasets']
    proposals = []
    from .guidance import verify_proposals
    catalog = read(root / 'construction/validation_catalog.json')
    for dataset in result['selections']:
        eq_path = root / 'models' / dataset / 'equation.json'
        if sha256(eq_path) != adopted[dataset]['equation_sha256']:
            raise ValueError(f'{dataset}: equation SHA-256 differs from selection manifest')
        proposals.extend(verify_proposals(
            root, dataset,
            catalog['datasets'][dataset]['baseline'] + catalog['datasets'][dataset]['extension'],
        ))
        example = infer(argparse.Namespace(external_root=str(root), dataset=dataset, waveforms=None))
        expected = read(root / 'models' / dataset / 'example_expected.json')
        error = float(np.max(np.abs(np.asarray(example['probabilities']) - expected['probabilities'])))
        if error > 1e-10:
            raise ValueError(f'{dataset}: waveform example mismatch')
        terms = example['predicted_vs_runnerup']
        if abs(terms['log_odds'] - terms['reconstructed']) > 1e-9:
            raise ValueError('Contrast reconstruction mismatch')
    data_hashed = 0
    if args.full_data:
        for row in read(REPOSITORY / 'manifests/data.json')['files']:
            if not row.get('sha256'):
                raise ValueError(f'Missing adopted data hash: {row["path"]}')
            if sha256(contained(root, row['path'])) != row['sha256']:
                raise ValueError(f'Data integrity mismatch: {row["path"]}')
            data_hashed += 1
    return dict(status='PASS', files_hashed=checked, guidance_proposals_checked=len(proposals),
                selected_datasets=list(result['selections']), training_performed=False,
                full_data_hashing=args.full_data, data_files_hashed=data_hashed)


def fit(args):
    root = external_root(args.external_root)
    catalog = read(root / 'construction/validation_catalog.json')['datasets'][args.dataset]
    rows = catalog['baseline'] + catalog['extension']
    matches = [r for r in rows if r['id'] == args.candidate]
    if len(matches) != 1:
        raise ValueError('Candidate identifier must resolve to exactly one construction input')
    row = matches[0]
    out = Path(args.output).resolve()
    if out.is_relative_to(root) or out.is_relative_to(REPOSITORY):
        raise ValueError('Reconstruction output must be outside the repository and artifact root')
    from .construction import fit_candidate
    return fit_candidate(root, args.dataset, row, out)


def main(command):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external-root', help='Optional artifact directory (defaults to evidence/reference-holdout)')
    if command in ('predict', 'fit'):
        parser.add_argument('--dataset', required=True, choices=['MAFAULDA', 'MD-CF', 'KAIST'])
    if command == 'predict':
        parser.add_argument('--waveforms', help='NPZ with native wave_0, wave_1, ...; default is verified example')
    if command == 'evaluate':
        parser.add_argument('--dataset', choices=['MAFAULDA', 'MD-CF', 'KAIST'])
        parser.add_argument('--role', choices=['VAL', 'TEST'], default='TEST')
        parser.add_argument('--native', action='store_true', help='Replay models from prepared native PSD')
    if command == 'verify':
        parser.add_argument('--full-data', action='store_true', help='Hash all prepared PSD files')
    if command == 'fit':
        parser.add_argument('--candidate', required=True)
        parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        result = {'select': select, 'predict': infer, 'evaluate': evaluate, 'verify': verify, 'fit': fit}[command](args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{command}: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
