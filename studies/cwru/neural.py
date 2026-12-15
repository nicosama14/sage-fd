"""Rebuilt teacher/IG construction, with TRAIN transforms fitted per partition.

Architecture and sampling follow the preserved joint-teacher sources. This
variant trains on CUDA, and never imports or writes archived campaign code.
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import os
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn

from common import digest, log, read, save, sha256
from xgsfd.data import mapped_npz
from xgsfd.guidance import frequency_profile
from xgsfd.metrics import score


class FrequencyPool(nn.Module):
    def __init__(self, cells=32):
        super().__init__()
        self.cells = cells

    def forward(self, x):
        n = x.shape[2]
        if n < self.cells:
            raise ValueError('Insufficient frequency cells')
        return torch.cat([x[:, :, j*n//self.cells:(j+1)*n//self.cells].mean((2, 3), keepdim=True)
                          for j in range(self.cells)], dim=2)


class GuideCNN(nn.Module):
    def __init__(self, channels, classes, settings):
        super().__init__()
        layers = []
        for width in settings['channels']:
            layers.append(nn.Sequential(nn.Conv2d(channels, width, 3, padding=1),
                                        nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d((4, 1), ceil_mode=True)))
            channels = width
        self.blocks = nn.Sequential(*layers)
        self.pool = FrequencyPool(settings['frequency_cells'])
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels*settings['frequency_cells'], settings['hidden']),
                                  nn.ReLU(), nn.Dropout(settings['dropout']), nn.Linear(settings['hidden'], classes))

    def forward(self, x):
        return self.head(self.pool(self.blocks(x)))


def setup(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class NativePSD:
    def __init__(self, corpus):
        self.corpus = corpus
        self.directory = corpus.source / f'data/prepared/{corpus.dataset}/psd'

    @lru_cache(maxsize=1)
    def acquisition(self, filename):
        path = self.directory / filename
        return mapped_npz(path) if path.suffix == '.npz' else np.load(path, mmap_mode='r')

    def get(self, index):
        row = self.corpus.samples[index]
        filename = Path(row['psd_relative_path'].replace('\\', '/')).name
        return self.acquisition(filename)[row['segment_index'], :, :self.corpus.settings['frequency_bins'], :]


def prepare_inputs(corpus, roles, destination):
    """No frozen normalizer is reused across partitions; TEST is prepared later."""
    destination = Path(destination)
    identity = dict(source_manifests=corpus.signature, roles=digest(roles),
                    transform='native TRAIN acquisition-median reference and per-cell population moments; float32 log PSD')
    stamp = destination / 'input_identity.json'
    if stamp.exists():
        if read(stamp) != identity:
            raise ValueError('Split normalization identity mismatch')
        return {r: np.load(destination / (r + '.npy'), mmap_mode='r') for r in ['TRAIN', 'VAL']}
    destination.mkdir(parents=True, exist_ok=True)
    native = NativePSD(corpus)
    train = corpus.indices(roles, 'TRAIN')
    per_acquisition = defaultdict(list)
    for i in train:
        p = native.get(i)
        per_acquisition[corpus.samples[i]['acquisition_id']].append(
            [float(np.median(v[v > 0])) for v in p])
    reference = np.median([np.median(v, axis=0) for v in per_acquisition.values()], axis=0)
    if np.any(reference <= 0) or not np.isfinite(reference).all():
        raise ValueError('No valid TRAIN reference')
    floor = reference * 1e-12
    shape = native.get(int(train[0])).shape
    total, square = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
    arrays = {}
    for role in ['TRAIN', 'VAL']:
        indices = corpus.indices(roles, role)
        partial = destination / (role + '.partial.npy')
        arr = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(indices), *shape))
        for j, i in enumerate(indices):
            values = (10*np.log10(np.maximum(native.get(i), floor[:, None, None]) / reference[:, None, None])).astype(np.float32)
            if role == 'TRAIN':
                total += values.astype(np.float64)
                square += values.astype(np.float64)**2
            else:
                values = (values - mean) / std
            arr[j] = values
        if role == 'TRAIN':
            mean = (total / len(indices)).astype(np.float32)
            std = np.sqrt(np.maximum(square / len(indices) - (total / len(indices))**2, 0))
            std = np.where(std < 1e-6, 1., std).astype(np.float32)
            for j in range(0, len(indices), 64):
                arr[j:j+64] = (arr[j:j+64] - mean) / std
            baseline = np.empty(shape, dtype=np.float32)
            for ch in range(shape[0]):
                for first in range(0, shape[1], 128):
                    baseline[ch, first:first+128] = np.median(np.array(arr[:, ch, first:first+128]), axis=0)
            np.savez_compressed(destination / 'normalizer.npz', reference=reference, floor=floor,
                                mean=mean, std=std, baseline=baseline)
        arr.flush()
        del arr
        path = destination / (role + '.npy')
        partial.replace(path)
        arrays[role] = np.load(path, mmap_mode='r')
        log(phase='fresh_inputs', dataset=corpus.dataset, role=role, observations=len(indices), split=destination.parent.name)
    native.acquisition.cache_clear()
    save(stamp, identity)
    return arrays


def test_inputs(corpus, roles, destination):
    destination = Path(destination)
    path = destination / 'TEST.npy'
    if path.exists():
        return np.load(path, mmap_mode='r')
    with np.load(destination / 'normalizer.npz') as z:
        reference, floor, mean, std = [z[k] for k in ['reference', 'floor', 'mean', 'std']]
    indices = corpus.indices(roles, 'TEST')
    native = NativePSD(corpus)
    partial = path.with_suffix('.partial.npy')
    out = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(indices), *mean.shape))
    for j, i in enumerate(indices):
        logged = (10*np.log10(np.maximum(native.get(i), floor[:, None, None]) / reference[:, None, None])).astype(np.float32)
        out[j] = (logged - mean) / std
    out.flush()
    del out
    partial.replace(path)
    native.acquisition.cache_clear()
    return np.load(path, mmap_mode='r')


def balanced_indices(samples, seed, epoch):
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(samples):
        if row['role'] != 'TRAIN':
            raise PermissionError('TRAIN-only sampler')
        groups[row['class_id']][row['acquisition_id']].append(i)
    rng = np.random.default_rng(seed + 7919*epoch)
    labels, queues = [], {label: [] for label in groups}
    indices = []
    for _ in samples:
        if not labels:
            labels = sorted(groups)
            rng.shuffle(labels)
        label = labels.pop()
        if not queues[label]:
            queues[label] = sorted(groups[label])
            rng.shuffle(queues[label])
        acq = queues[label].pop()
        indices.append(int(rng.choice(groups[label][acq])))
    return indices


def predict(model, x, batch=32, device='cuda'):
    model.eval()
    out = []
    with torch.no_grad():
        for first in range(0, len(x), batch):
            out.append(torch.softmax(model(torch.from_numpy(np.array(x[first:first+batch])).to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def train_teacher(corpus, roles, inputs, seed, settings, destination, threads=4):
    setup(seed, threads)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    identity = dict(seed=seed, settings=settings, roles=digest(roles), source_manifests=corpus.signature,
                    code=sha256(__file__), device='cuda_float32_no_TF32', variant='native_spectral_teacher')
    identity_path = destination / 'identity.json'
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError('Teacher identity mismatch')
    save(identity_path, identity)
    model = GuideCNN(len(corpus.settings['channels']), len(corpus.settings['labels']), settings).cuda()
    if (destination / 'complete.json').exists():
        checkpoint = torch.load(destination / 'best.pt', map_location='cuda', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        return model, read(destination / 'complete.json')
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    train = corpus.indices(roles, 'TRAIN')
    val = corpus.indices(roles, 'VAL')
    samples = corpus.role_samples(train, 'TRAIN')
    best, wait, curves = -1., 0, []
    for epoch in range(settings['epochs']):
        began = time.perf_counter()
        model.train()
        order = balanced_indices(samples, seed, epoch)
        losses = []
        for first in range(0, len(order), settings['batch_size']):
            ids = order[first:first+settings['batch_size']]
            x = torch.from_numpy(np.array(inputs['TRAIN'][ids])).cuda()
            y = torch.from_numpy(corpus.labels[train][ids]).cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite teacher loss')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        p = predict(model, inputs['VAL'], settings['batch_size'])
        metric = score(corpus.labels[val], p)
        if metric['macro_f1'] > best + 1e-12:
            best, wait = metric['macro_f1'], 0
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, seed=seed, settings=settings,
                            VAL=metric, identity=digest(identity)), destination / 'best.pt')
        else:
            wait += 1
        row = dict(epoch=epoch+1, loss=float(np.mean(losses)), VAL=metric['macro_f1'],
                   seconds=time.perf_counter()-began, selected=wait == 0)
        curves.append(row)
        save(destination / 'curves.json', curves)
        log(phase='teacher_epoch', dataset=corpus.dataset, split=destination.parent.name, seed=seed, **row)
        if wait >= settings['patience']:
            break
    checkpoint = torch.load(destination / 'best.pt', map_location='cuda', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    summary = dict(seed=seed, epochs=len(curves), best_epoch=checkpoint['epoch'], VAL=checkpoint['VAL'],
                   parameters=sum(p.numel() for p in model.parameters()), peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                   checkpoint_sha256=sha256(destination / 'best.pt'), TEST_accessed=False)
    save(destination / 'complete.json', summary)
    return model, summary


def discovery_indices(corpus, roles, cap=12, seed=28101):
    train = corpus.indices(roles, 'TRAIN')
    by_acq = defaultdict(list)
    for local, global_index in enumerate(train):
        by_acq[corpus.samples[global_index]['acquisition_id']].append(local)
    metadata = {r['acquisition_id']: r for r in corpus.parents}
    pools = defaultdict(lambda: defaultdict(list))
    for acq in sorted(by_acq):
        p = metadata[acq]
        condition = p['condition']
        if corpus.dataset == 'MAFAULDA':
            condition = int(float(condition) >= 25) + int(float(condition) >= 45)
        stratum = (str(condition), str(p.get('severity')), str(p.get('native_state', '')))
        pools[p['class_id']][stratum].append(acq)
    rng = np.random.default_rng(seed)
    selected = []
    for label, strata in sorted(pools.items()):
        queues = [sorted(v) for _, v in sorted(strata.items())]
        for q in queues:
            rng.shuffle(q)
        chosen = []
        while any(queues) and len(chosen) < cap:
            for q in queues:
                if q and len(chosen) < cap:
                    chosen.append(q.pop())
        for acq in chosen:
            ids = sorted(by_acq[acq], key=lambda j: corpus.samples[train[j]]['segment_index'])
            selected.append(ids[(len(ids)-1)//2])
    return np.array(selected, dtype=int)


def integrated_gradients(model, x, baseline, labels, nodes):
    points, weights = np.polynomial.legendre.leggauss(nodes)
    points, weights = (points+1)/2, weights/2
    delta = x-baseline
    total = torch.zeros_like(x, dtype=torch.float64)
    classes = model(x).shape[-1]

    def margin(values, y):
        return (classes*values.gather(1, y[:, None]).squeeze(1)-values.sum(1))/(classes-1)

    for first in range(0, nodes, 8):
        alpha = torch.tensor(points[first:first+8], dtype=x.dtype, device=x.device)
        z = (baseline[None] + alpha[:, None, None, None, None]*delta[None]).flatten(0, 1).detach().requires_grad_(True)
        g = torch.autograd.grad(margin(model(z), labels.repeat(len(alpha))).sum(), z)[0]
        weight = torch.tensor(weights[first:first+8], dtype=torch.float64, device=x.device)
        total += (g.reshape(len(alpha), *x.shape).double()*weight[:, None, None, None, None]).sum(0)
    attr = total*delta.double()
    with torch.no_grad():
        difference = (margin(model(x), labels)-margin(model(baseline.expand_as(x)), labels)).double()
    error = attr.flatten(1).sum(1)-difference
    return attr.detach().cpu().numpy(), error.cpu().numpy(), difference.cpu().numpy()


def guidance(corpus, roles, inputs, model, seed, input_directory, destination):
    model.eval()
    destination = Path(destination)
    stamp = destination / 'guidance.json'
    if stamp.exists():
        status = read(stamp)
        with np.load(destination / 'profiles.npz') as z:
            return {k: z[k].copy() for k in z.files}, status
    destination.mkdir(parents=True, exist_ok=True)
    train = corpus.indices(roles, 'TRAIN')
    selected = discovery_indices(corpus, roles)
    values = np.array(inputs['TRAIN'][selected])
    labels = corpus.labels[train[selected]]
    p = predict(model, values)
    correct = p.argmax(1) == labels
    # Conventional controls use the entire fixed TRAIN discovery cohort.
    means = np.stack([values[labels == k].astype(float).mean((0, 3)) for k in range(len(corpus.settings['labels']))])
    variances = np.stack([values[labels == k].astype(float).mean(-1).var(0) for k in range(len(means))])
    fisher_channels = means.var(0)/np.maximum(variances.mean(0), 1e-12)
    fisher = (fisher_channels/np.maximum(fisher_channels.sum(-1, keepdims=True), 1e-30)).mean(0)
    profiles = dict(Fisher=fisher/fisher.sum(), Fisher_channels=fisher_channels.sum(1))
    with np.load(Path(input_directory) / 'normalizer.npz') as z:
        baseline = z['baseline'].copy()
    input_mass = np.abs(values-baseline).sum(-1)
    mass_by_class = np.stack([input_mass[labels == k].mean(0) for k in range(len(means))])
    normalized = mass_by_class/np.maximum(mass_by_class.sum(-1, keepdims=True), 1e-30)
    inp = normalized.mean(1).max(0)
    profiles['input_magnitude'] = inp/inp.sum()
    status = dict(seed=seed, discovery_acquisitions=len(selected), correctly_classified=int(correct.sum()),
                  TRAIN_samples=[corpus.samples[train[i]]['sample_id'] for i in selected],
                  IG_valid=False, correct_class_counts=dict(CounterMap(labels[correct])),
                  conventional_cohort='all fixed TRAIN discovery acquisitions, independent of teacher correctness')
    if set(labels[correct]) == set(range(len(means))):
        values, labels = values[correct], labels[correct]
        for nodes in [64, 128, 256, 512]:
            attrs, errors, differences = [], [], []
            for first in range(0, len(values), 2):
                a, e, d = integrated_gradients(model, torch.from_numpy(values[first:first+2]).cuda(),
                    torch.from_numpy(baseline[None]).cuda(), torch.from_numpy(labels[first:first+2]).cuda(), nodes)
                attrs.append(a)
                errors.extend(e)
                differences.extend(d)
            attr = np.concatenate(attrs)
            error, difference = np.abs(errors), np.abs(differences)
            small = difference < .001
            rel = error[~small]/difference[~small]
            diagnostic = dict(nodes=nodes, relative_median=float(np.median(rel)) if len(rel) else 0.,
                              relative_p95=float(np.quantile(rel, .95)) if len(rel) else 0.,
                              small_absolute_max=float(error[small].max()) if small.any() else 0.,
                              max_absolute_error=float(error.max()))
            status['completeness'] = diagnostic
            log(phase='IG_completeness', dataset=corpus.dataset, seed=seed, **diagnostic)
            if diagnostic['relative_median'] <= .01 and diagnostic['relative_p95'] <= .05 and diagnostic['small_absolute_max'] <= 1e-5:
                positive = np.stack([np.maximum(attr[labels == k], 0).sum(-1).mean(0) for k in range(len(means))])
                absolute = np.stack([np.abs(attr[labels == k]).sum((2, 3)).mean(0) for k in range(len(means))])
                profiles['IG'] = frequency_profile(positive)
                profiles['IG_channels'] = (absolute/absolute.sum(1, keepdims=True)).mean(0)
                profiles['permuted_IG'] = profiles['IG'][np.random.default_rng(seed+313).permutation(len(profiles['IG']))]
                np.savez_compressed(destination / 'IG_details.npz', positive=positive, absolute=absolute,
                                    errors=errors, differences=differences)
                status['IG_valid'] = True
                break
    np.savez_compressed(destination / 'profiles.npz', **profiles)
    save(stamp, status)
    return profiles, status


def CounterMap(values):
    return {str(int(k)): int(np.sum(values == k)) for k in np.unique(values)}
