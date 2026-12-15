"""Fresh grouped-partition pilot, with per-teacher and portfolio selections."""
from itertools import combinations
from pathlib import Path
import time
import numpy as np

from common import (Corpus, digest, evaluate, fit_grid, log, public, read, save, select,
                    sha256)
from neural import (GuideCNN, guidance, predict, prepare_inputs, setup, test_inputs,
                    train_teacher)
from xgsfd.features import mean_features
from xgsfd.metrics import acquisition_weights, score
from xgsfd.regions import channel_subset, coverage_regions, narrow_regions, top_windows
from xgsfd.selection import baseline_select, extend


def ridge_regions(corpus, roles, destination):
    """All integer 32-bin windows; weighted dual ridge, alpha=N.

    The descriptor bank is a partition-specific TRAIN cache.
    CUDA float64 computes the kernel; extraction still uses native spectral5.
    """
    import torch
    destination = Path(destination)
    selection = destination / 'selection.json'
    if selection.exists():
        return read(selection)['bounds']
    destination.mkdir(parents=True, exist_ok=True)
    train = corpus.indices(roles, 'TRAIN')
    q = corpus.mean_psd()
    windows = [[a, a+32] for a in range(q.shape[-1]-31)]
    n, g, d = len(train), len(windows), q.shape[1]*5
    bank_path = destination / 'TRAIN_windows.npy'
    bank = np.lib.format.open_memmap(bank_path, mode='w+', dtype=np.float32, shape=(n, g, d))
    began = time.perf_counter()
    for first in range(0, n, 32):
        ids = train[first:first+32]
        for ch in range(q.shape[1]):
            bank[first:first+len(ids), :, ch*5:(ch+1)*5] = mean_features(q[ids, ch], windows, 'spectral5')
    bank.flush()
    weights = acquisition_weights(corpus.role_samples(train, 'TRAIN'))
    sw = np.sqrt(weights)
    target = np.eye(len(corpus.settings['labels']))[corpus.labels[train]]
    target = (target-np.average(target, axis=0, weights=weights))*sw[:, None]
    kernel = torch.zeros((n, n), dtype=torch.float64, device='cuda')
    moments = []
    for first in range(0, g, 16):
        z = np.array(bank[:, first:first+16], dtype=float).reshape(n, -1)
        mean, std = z.mean(0), z.std(0)
        std = np.where(std < 1e-6, 1., std)
        z = (z-mean)/std
        center = np.average(z, axis=0, weights=weights)
        z = torch.from_numpy((z-center)*sw[:, None]).cuda()
        kernel.addmm_(z, z.T)
        moments.append((mean, std, center))
    kernel.diagonal().add_(n)
    dual = torch.cholesky_solve(torch.from_numpy(target).cuda(), torch.linalg.cholesky(kernel))
    del kernel
    scores = np.empty(g)
    for j, first in enumerate(range(0, g, 16)):
        z = np.array(bank[:, first:first+16], dtype=float).reshape(n, -1)
        mean, std, center = moments[j]
        z = torch.from_numpy(((z-mean)/std-center)*sw[:, None]).cuda()
        coef = (z.T @ dual).reshape(-1, d, target.shape[1])
        scores[first:first+len(coef)] = coef.square().sum((1, 2)).cpu().numpy()
    bounds = top_windows(scores, 2)
    np.savez_compressed(destination / 'scores.npz', scores=scores)
    save(selection, dict(bounds=bounds, roles_sha256=digest(roles), source_manifests=corpus.signature,
                         alpha=n, algorithm='weighted joint ridge over every 32-bin window; squared coefficient block norms',
                         seconds=time.perf_counter()-began, numerical_variant='CUDA float64 kernel and solve'))
    del bank, dual
    torch.cuda.empty_cache()
    log(phase='ridge_selected', dataset=corpus.dataset, bounds=bounds, seconds=time.perf_counter()-began)
    return bounds


def fresh_partition(config, ds, split_id, seeds=None, epochs=None, teacher_only=False, classifier_fit=None):
    import torch
    corpus = Corpus(config, ds)
    saved = read(Path(config['output_root']) / f'splits/{ds}/splits.json')
    choices = saved['repeated'] + saved['condition_holdouts']
    split = next(s for s in choices if s['id'] == split_id)
    roles = split['roles']
    mode = 'fresh_smoke' if epochs is not None else config.get('fresh_directory', 'fresh')
    destination = Path(config['output_root']) / mode / ds / split_id
    if (destination / 'summary.json').exists():
        raise FileExistsError('Partition already complete; inspect saved results')
    if (destination / 'selection.json').exists():
        raise FileExistsError('Partition already frozen; resume must preserve that selection')
    setup(config['teacher_seeds'][0], config['threads'])
    settings = dict(config['teacher'])
    if epochs is not None:
        settings['epochs'] = epochs
    input_directory = corpus.directory / 'normalizations' / digest(roles)[:20]
    inputs = prepare_inputs(corpus, roles, input_directory)
    save(destination / 'run_identity.json', dict(configuration=config, split=split,
        code_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
        source_manifests=corpus.signature, input_directory=str(input_directory)))
    teachers, guides, teacher_directories = {}, {}, {}
    for seed in seeds or config['teacher_seeds']:
        teacher_directory = destination / str(seed)
        pilot = Path(config['output_root']) / 'fresh' / ds / split_id / str(seed)
        if config.get('reuse_compatible_pilot_teachers') and (pilot / 'complete.json').exists():
            # train_teacher validates the exact roles, settings, native manifests,
            # neural source hash and device identity before loading these weights.
            teacher_directory = pilot
        teacher_directories[seed] = teacher_directory
        model, status = train_teacher(corpus, roles, inputs, seed, settings, teacher_directory, config['threads'])
        status = dict(status, source_directory=str(teacher_directory))
        teachers[seed] = status
        if not teacher_only:
            guides[seed] = guidance(corpus, roles, inputs, model, seed, input_directory, teacher_directory / 'guidance')
        del model
        torch.cuda.empty_cache()
    if teacher_only:
        save(destination / 'smoke.json', dict(teachers=teachers, status='ENGINEERING_ONLY', split=split,
                                             code_sha256=sha256(__file__), new_partition_TRAIN_statistics=True))
        return
    # Construct every candidate using this partition's TRAIN-only profiles.
    bases, extensions, comparison, matrices = [], [], [], {}
    c, f = len(corpus.settings['channels']), corpus.settings['frequency_bins']

    def add(name, bounds, family='spectral5', selected=None, local=False, recipe='N0A0',
            seed=None, template=None, dependency=False, pool=None):
        selected = list(range(c)) if selected is None else selected
        geometry = [bounds if ch in selected else [] for ch in range(c)]
        features, cases = corpus.features(geometry, family, local)
        rows = (classifier_fit or fit_grid)(corpus, roles, features, recipe, config['C'], name)
        for row in rows:
            row.update(geometry=geometry, channel_intervals=geometry, selected_channels=selected,
                       family=family, seed=seed, template=template, neural_dependency=dependency,
                       VAL_max_logloss=row['VAL_logloss'], VAL_balanced_logloss=row['VAL_nominal_logloss'],
                       mode='narrow_positive' if local else ('sensor_subset' if len(selected) < c else 'full_coverage'))
            matrices[(row['id'], row['recipe'])] = features
        if pool is not None:
            pool.extend(rows)
        comparison.extend(rows)
        log(phase='fresh_VAL', dataset=ds, split=split_id, id=name, recipe=recipe,
            VAL=max(row['VAL'] for row in rows), VAL_worst=max(row['VAL_worst'] for row in rows))

    def uniform(n):
        e = np.linspace(0, f, n+1, dtype=int)
        return [[int(a), int(b)] for a, b in zip(e[:-1], e[1:])]

    for seed, (profiles, status) in guides.items():
        for name, n in [('G', 1), ('B2', 2), ('B4', 4)]:
            add(f'{name}_{seed}', uniform(n), seed=seed, template=name, pool=bases)
        for n in [2, 4]:
            add(f'power_B{n}_{seed}', uniform(n), family='micro5', seed=seed, pool=extensions)
        if status['IG_valid']:
            for count in [1, 2]:
                if count < c:
                    chosen = channel_subset(profiles['IG_channels'], count)
                    add(f'C{count}_{seed}', uniform(2), selected=chosen, seed=seed, template=f'C{count}',
                        dependency=True, pool=bases)
                    add(f'power_C{count}_{seed}', uniform(2), family='micro5', selected=chosen,
                        seed=seed, dependency=True, pool=extensions)
            for n in [2, 4]:
                bounds = narrow_regions(profiles['IG'], n)
                add(f'L{n}_{seed}', bounds, local=True, recipe='N1A1', seed=seed, template=f'L{n}',
                    dependency=True, pool=bases)
                add(f'power_L{n}_{seed}', bounds, family='micro5', local=True, seed=seed, dependency=True, pool=extensions)
                add(f'power_P{n}_{seed}', coverage_regions(profiles['IG'], n), family='micro5',
                    seed=seed, dependency=True, pool=extensions)
        for method in ['Fisher', 'permuted_IG', 'input_magnitude']:
            if method not in profiles:
                continue
            if ds == 'MAFAULDA' and method == 'Fisher':
                add(f'Fisher_channels_{seed}', uniform(2), selected=channel_subset(profiles['Fisher_channels'], 2), seed=seed)
            elif ds == 'MD-CF':
                for family in ['spectral5', 'micro5']:
                    add(f'{method}_P4_{family}_{seed}', coverage_regions(profiles[method], 4), family=family, seed=seed)
            elif ds == 'KAIST':
                for recipe in ['N0A0', 'N1A0', 'N0A1', 'N1A1']:
                    add(f'{method}_{seed}', narrow_regions(profiles[method], 2), local=True, recipe=recipe, seed=seed)
        if ds == 'KAIST' and status['IG_valid']:
            for recipe in ['N0A0', 'N1A0', 'N0A1']:
                add(f'L2_{seed}', narrow_regions(profiles['IG'], 2), local=True, recipe=recipe, seed=seed)
    if ds == 'MAFAULDA':
        for pair in combinations(range(c), 2):
            add('pair_'+'_'.join(map(str, pair)), uniform(2), selected=list(pair))
    elif ds == 'MD-CF':
        add('uniform20_power', uniform(4), family='micro5')
    elif ds == 'KAIST':
        bounds = ridge_regions(corpus, roles, destination / 'ridge')
        for recipe in ['N0A0', 'N1A0', 'N0A1', 'N1A1']:
            add('joint_ridge', bounds, local=True, recipe=recipe)
    decisions = {}
    # Match the original micro5 policy: choose C by nominal VAL, smaller C
    # on ties, then apply the robust admission and no-budget-growth conditions.
    extensions = [min((r for r in extensions if r['id'] == name), key=lambda r: (-r['VAL'], r['C']))
                  for name in sorted({r['id'] for r in extensions})]
    for seed in teachers:
        base = baseline_select([r for r in bases if r['seed'] == seed])
        winner, audit = extend(base, [r for r in extensions if r['seed'] == seed])
        decisions[f'SAGE_single_{seed}'] = winner
    portfolio_base = baseline_select(bases)
    decisions['SAGE_portfolio'], audit = extend(portfolio_base, extensions)
    for name in sorted({r['id'] for r in comparison}):
        subset = [r for r in comparison if r['id'] == name]
        decisions[name+'__best_robust'] = select(subset)
        best = max(r['VAL'] for r in subset)
        decisions[name+'__best_nominal'] = min((r for r in subset if r['VAL'] >= best-1e-12),
            key=lambda r: (r['VAL_nominal_logloss'], r['C'], r['recipe']))
    if ds == 'MAFAULDA':
        decisions['VAL_pair_search'] = select([r for r in comparison if r['id'].startswith('pair_')])
    save(destination / 'selection.json', dict(variant=config['variant'], split=split, configuration=config,
        candidate_metadata=[public(r) for r in comparison], teachers=teachers, input_directory=str(input_directory),
        guidance={str(seed): status for seed, (_, status) in guides.items()},
        decisions={name: public(row) for name, row in decisions.items()}, extension_audit=audit,
        TEST_accessed_during_selection=False,
        variant_notes=['CUDA teacher training', 'fresh TRAIN normalizers', 'local micro5 now has finite-view VAL evaluation',
                       'baseline recipes selected with VAL only', 'all source acquisitions were previously exposed historically']))
    # TEST is read only after the complete candidate/portfolio selections are saved.
    results, unique = {}, {}
    for name, row in decisions.items():
        key = digest(public(row))
        if key not in unique:
            features = matrices[(row['id'], row['recipe'])]
            unique[key] = evaluate(corpus, roles, row, features, destination / 'evaluations' / key[:20])
        results[name] = unique[key]
    xt = test_inputs(corpus, roles, input_directory)
    teacher_results = {}
    for seed, status in teachers.items():
        model = GuideCNN(c, len(corpus.settings['labels']), settings).cuda()
        state = torch.load(teacher_directories[seed] / 'best.pt', map_location='cuda', weights_only=True)
        model.load_state_dict(state['model'])
        p = predict(model, xt)
        teacher_results[str(seed)] = score(corpus.labels[corpus.indices(roles, 'TEST')], p)
        ids = corpus.indices(roles, 'TEST')
        (destination / str(seed)).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / str(seed) / 'TEST.npz', probabilities=p,
            sample_ids=[corpus.samples[i]['sample_id'] for i in ids],
            acquisitions=[corpus.samples[i]['acquisition_id'] for i in ids], labels=corpus.labels[ids])
        del model
    summary = dict(status='COMPLETE', split=split_id, variant=config['variant'], results=results,
                   teacher_TEST=teacher_results, source_manifests=corpus.signature,
                   inference='explicit nominal geometry; teacher absent from deployed equation',
                   uncertainty_scope='single grouped outer partition; no independent replicate claim')
    save(destination / 'summary.json', summary)
    for name in ['SAGE_portfolio']+[f'SAGE_single_{seed}' for seed in teachers]:
        log(phase='fresh_complete', dataset=ds, split=split_id, method=name,
            TEST=results[name]['TEST'], TEST_worst=results[name]['TEST_worst'])


def campaign(config, phase, datasets):
    """One acquisition-CV pass first; no assumption that repeated folds are IID."""
    directory = config.get('fresh_directory', 'fresh')
    root = Path(config['output_root'])
    for ds in datasets:
        obj = read(root / f'splits/{ds}/splits.json')
        if phase == 'cv':
            seeds = config['split_seeds'][:config.get('execution_repetitions', 1)]
            partitions = [s for s in obj['repeated'] if s['seed'] in seeds]
        else:
            partitions = obj['condition_holdouts']
        save(root / f'campaign_{directory}_{phase}_{ds}.json', dict(phase=phase, dataset=ds,
            configuration=config, partitions=[s['id'] for s in partitions], code_sha256=sha256(__file__)))
        for split in partitions:
            summary = root / directory / ds / split['id'] / 'summary.json'
            if summary.exists():
                log(phase='reuse_complete_partition', dataset=ds, split=split['id'])
                continue
            fresh_partition(config, ds, split['id'])


def teacher_check(config):
    import torch
    setup(28101, config['threads'])
    ds = 'KAIST'
    checkpoint = Path(config['source_root']) / 'construction/teachers/KAIST/1734/checkpoint.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = GuideCNN(4, 5, config['teacher']).eval()
    model.load_state_dict(state['model'])
    generator = np.random.default_rng(28101)
    x = torch.from_numpy(generator.standard_normal((2, 4, 5000, 5)).astype(np.float32))
    with torch.no_grad():
        cpu = model(x).numpy()
        gpu = model.cuda()(x.cuda()).cpu().numpy()
    np.testing.assert_allclose(cpu, gpu, rtol=1e-4, atol=1e-4)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    began = time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x.cuda()).square().mean()
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    result = dict(status='TEACHER_PREFLIGHT_PASS', strict_frozen_state_dict_loaded=True,
                  parameters=sum(p.numel() for p in model.parameters()), CPU_GPU_max_logit_error=float(np.abs(cpu-gpu).max()),
                  synthetic_optimizer_steps=3, seconds=time.perf_counter()-began,
                  GPU=torch.cuda.get_device_name(0), peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                  training_source='preserved GuideCNN architecture; no archived module imports')
    save(Path(config['output_root']) / 'teacher_preflight.json', result)
    log(**result)
