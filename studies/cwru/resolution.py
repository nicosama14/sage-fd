"""Equal-budget CWRU resolution study under full spectral coverage."""
from pathlib import Path
import time

from refinement import (ROOT, compact_select, consensus, get_source, nominal_select,
                        normalized, uniform)
from common import digest, fit_grid, log, public, read, save, sha256
from xgsfd.regions import coverage_regions
import numpy as np


def freeze(config, settings, split):
    corpus, source, roles = get_source(config, settings, 'CWRU', split)
    out = Path(config['output_root']) / settings['destination_directory'] / 'resolution/CWRU' / split
    dependencies = [Path(__file__), Path(__file__).with_name('refinement.py'),
                    Path(__file__).with_name('common.py'), ROOT / 'src/xgsfd/features.py',
                    ROOT / 'src/xgsfd/regions.py']
    identity = dict(settings=settings, roles_sha256=digest(roles), source_signature=corpus.signature,
                    code={p.name: sha256(p) for p in dependencies})
    if (out / 'identity.json').exists() and read(out / 'identity.json') != identity:
        raise ValueError('Resolution run identity mismatch')
    if (out / 'selection.json').exists():
        return
    save(out / 'identity.json', identity)
    for p in dependencies:
        target = out.parent.parent.parent / 'source' / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) != sha256(p):
            raise ValueError('Source snapshot changed')
        if not target.exists():
            target.write_bytes(p.read_bytes())
    profile, channels, provenance = consensus(corpus, source, roles, settings['teacher_seeds'])
    fisher = []
    for teacher in source['teachers'].values():
        with np.load(Path(teacher['source_directory']) / 'guidance/profiles.npz') as z:
            fisher.append(normalized(z['Fisher']))
    profiles = dict(IG_consensus=profile, Fisher=np.mean(fisher, axis=0),
                    permuted_consensus=profile[np.random.default_rng(settings['permutation_seed']).permutation(len(profile))])
    np.savez_compressed(out / 'profiles.npz', **profiles)
    candidates = []
    for selector in settings['selectors']:
        for count in settings['region_counts']:
            geometry = [uniform(len(profile), count) if selector == 'uniform'
                        else coverage_regions(profiles[selector], count)]
            for family in settings['families']:
                name = f'{selector}_{family}_D{count*5}'
                spec = dict(id=name, family=family, local=False, recipe='N0A0',
                            selector=selector, geometry=geometry)
                directory = out / 'fits' / name
                if (directory / 'rows.json').exists():
                    candidates.extend(read(directory / 'rows.json'))
                    continue
                began = time.perf_counter()
                features, _ = corpus.features(geometry, family)
                rows = fit_grid(corpus, roles, features, 'N0A0', settings['C'], name)
                kept = []
                for row in rows:
                    row.update(spec=spec, selected_channels=[0], family=family, selector=selector)
                    path = directory / f"C{row['C']:g}.npz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, coef=row['model'].coef_, intercept=row['model'].intercept_,
                                        mean=row['mean'], std=row['std'])
                    row['fit_path'] = str(path)
                    kept.append(public(row))
                save(directory / 'rows.json', kept)
                candidates.extend(kept)
                corpus._features.clear()
                log(phase='resolution_VAL', split=split, id=name, best_VAL=max(r['VAL'] for r in rows),
                    seconds=time.perf_counter()-began)
    decisions = {name: nominal_select([r for r in candidates if r['id'] == name])
                 for name in sorted({r['id'] for r in candidates})}
    for selector in settings['selectors']:
        pool = [r for r in candidates if r['selector'] == selector]
        decisions[selector+'__best_nominal'] = nominal_select(pool)
        decisions[selector+'__compact_1pp'] = compact_select(pool, settings['compact_margin'])
    decisions['all__best_nominal'] = nominal_select(candidates)
    decisions['all__compact_1pp'] = compact_select(candidates, settings['compact_margin'])
    save(out / 'selection.json', dict(settings=settings, source=source['split'], candidates=candidates,
        decisions=decisions, consensus_provenance=provenance, TEST_used_for_selection=False,
        new_teacher_training=False, historical_TEST_exposed=True, status='FROZEN_DEVELOPMENT_SELECTION'))
