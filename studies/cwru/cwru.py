"""Bounded ISIE-style STFT/Grad-CAM adaptation with shared native observations.

This is explicitly an adaptation: the supplied paper leaves padding, display
range, and peak-versus-quantile threshold details open. All choices below are
recorded and selected with TRAIN/VAL; published ISIE metrics are not reused.
"""
from collections import defaultdict
from pathlib import Path
import json
import time
import numpy as np

from common import Corpus, digest, log, read, save, sha256, fit_grid, public
from neural import balanced_indices, predict, setup
from xgsfd.signal import native_psd
from xgsfd.metrics import score
from xgsfd.model import probabilities


def prepare(config):
    from scipy.io import loadmat
    from scipy.signal import stft
    import torch
    import torch.nn.functional as F
    from matplotlib import colormaps

    root = Path(config['output_root']) / 'CWRU'
    feasibility = read(root / 'feasibility.json')
    source = root / 'corpus'
    directory = source / 'data/prepared/CWRU'
    ready = directory / 'READY.json'
    settings = dict(fs_hz=12000, min_hz=2, max_hz=5998, frequency_bins=2999,
                    channels=['DE'], labels=['healthy', 'ball', 'inner', 'outer'])
    if ready.exists():
        return source
    if (root/'RGB.npy').exists() and (root/'STFT_magnitude.partial.npy').exists():
        return recover_preparation(config)
    (directory / 'psd').mkdir(parents=True, exist_ok=True)
    (directory / 'manifests').mkdir(parents=True, exist_ok=True)
    roles = feasibility['grouped_splits'][0]['roles']
    acquisitions = sorted(feasibility['acquisitions'], key=lambda r: (['TRAIN','VAL','TEST'].index(roles[r['acquisition_id']]), r['acquisition_id']))
    seconds = sum(r['complete_seconds'] for r in acquisitions)
    images = np.lib.format.open_memmap(root / 'RGB.partial.npy', mode='w+', dtype=np.float32, shape=(seconds,3,256,256))
    magnitudes = np.lib.format.open_memmap(root / 'STFT_magnitude.partial.npy', mode='w+', dtype=np.float32, shape=(seconds,120,197))
    rows = defaultdict(list)
    offset = 0
    for number, acquisition in enumerate(acquisitions):
        raw = loadmat(acquisition['source_files'][0]['path'], variable_names=['signal'])['signal'].reshape(-1)
        current_hash = __import__('hashlib').sha256(np.ascontiguousarray(raw, dtype='<f8').tobytes()).hexdigest()
        if current_hash != acquisition['signal_sha256']:
            raise ValueError('CWRU signal identity changed since feasibility check')
        path = directory / 'psd' / (acquisition['signal_sha256'] + '.npy')
        psd = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                      shape=(acquisition['complete_seconds'],1,2999,5))
        role = roles[acquisition['acquisition_id']]
        for second in range(acquisition['complete_seconds']):
            signal = np.array(raw[second*12000:(second+1)*12000], dtype=float)
            signal -= signal.mean()
            psd[second,0] = native_psd(signal, settings)
            frequency, times, z = stft(signal, fs=12000, window='hann', nperseg=240, noverlap=180,
                                       boundary=None, padded=False)
            mag = np.abs(z[1:]).astype(np.float32)
            if mag.shape != (120,197):
                raise ValueError('Unexpected ISIE-style STFT shape')
            magnitudes[offset] = mag
            db = 20*np.log10(np.maximum(mag, 1e-30)/max(float(mag.max()),1e-30))
            resized = F.interpolate(torch.from_numpy(db[None,None]), size=(256,256), mode='bilinear', align_corners=False)[0,0].numpy()
            rgb = colormaps['jet'](np.clip((resized+80)/80,0,1))[...,:3].transpose(2,0,1)
            images[offset] = 2*rgb-1
            rows[role].append(dict(dataset='CWRU', acquisition_id=acquisition['acquisition_id'], group_id=acquisition['acquisition_id'],
                role=role, class_id=acquisition['class_id'], fs_hz=12000, channel_index=0, channel_name='DE',
                sample_id=f"CWRU|{acquisition['acquisition_id']}|second={second}|DE", segment_index=second,
                length_samples=12000, offset_samples=second*12000, psd_relative_path='psd/'+path.name))
            offset += 1
        psd.flush()
        del psd
        acquisition.update(dataset='CWRU', role=role, psd_relative_path='psd/'+path.name)
        if number % 16 == 0:
            log(phase='CWRU_prepare', acquisition=number, total=len(acquisitions), seconds_written=offset)
    for arr in [images, magnitudes]:
        arr.flush()
        arr._mmap.close()
    del images, magnitudes
    (root / 'RGB.partial.npy').replace(root / 'RGB.npy')
    (root / 'STFT_magnitude.partial.npy').replace(root / 'STFT_magnitude.npy')
    for role, records in rows.items():
        (directory / f'manifests/{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    (directory / 'manifests/acquisitions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in acquisitions), encoding='utf-8')
    save(directory / 'settings.json', settings)
    identity = dict(variant='ISIE_style_STFT_GradCAM', observations=offset, unique_acquisitions=len(acquisitions),
        source_feasibility_sha256=sha256(root/'feasibility.json'), source_code_sha256=sha256(__file__),
        STFT=dict(window='periodic Hann', samples=240, overlap_samples=180, frequency_hz=[50,6000], magnitude='abs(scipy.signal.stft), spectrum scaling'),
        image=dict(shape=[3,256,256], interpolation='bilinear align_corners=False; row zero is 50Hz',
                   range_db=80, reference='each segment peak; fixed stateless transform', colormap='matplotlib jet', normalization='2*RGB-1'),
        features='STFT linear magnitude mean, population variance, RMS, standardized third and fourth central moments',
        split_group='exact signal SHA256; duplicate aliases remain in the same acquisition',
        adaptation=True, formal_ISIE_reproduction=False)
    save(ready, identity)
    save(Path(config['output_root']) / 'splits/CWRU/splits.json', dict(repeated=feasibility['grouped_splits'], condition_holdouts=[]))
    return source


def recover_preparation(config):
    """Finalize the completed arrays after the diagnosed Windows mmap rename lock."""
    from scipy.io import loadmat
    from scipy.signal import stft
    root=Path(config['output_root'])/'CWRU'
    source=root/'corpus'
    directory=source/'data/prepared/CWRU'
    feasibility=read(root/'feasibility.json')
    roles=feasibility['grouped_splits'][0]['roles']
    acquisitions=sorted(feasibility['acquisitions'],key=lambda r: (['TRAIN','VAL','TEST'].index(roles[r['acquisition_id']]),r['acquisition_id']))
    settings=dict(fs_hz=12000,min_hz=2,max_hz=5998,frequency_bins=2999,channels=['DE'],labels=['healthy','ball','inner','outer'])
    count=sum(r['complete_seconds'] for r in acquisitions)
    rgb=np.load(root/'RGB.npy',mmap_mode='r')
    magnitude=np.load(root/'STFT_magnitude.partial.npy',mmap_mode='r')
    if rgb.shape!=(count,3,256,256) or magnitude.shape!=(count,120,197):
        raise ValueError('Incomplete CWRU array shape; do not publish the preparation')
    rows=defaultdict(list)
    offset=0
    for index,acquisition in enumerate(acquisitions):
        path=directory/'psd'/(acquisition['signal_sha256']+'.npy')
        psd=np.load(path,mmap_mode='r')
        if psd.shape!=(acquisition['complete_seconds'],1,2999,5):
            raise ValueError('Incomplete native CWRU PSD')
        if index in [0,len(acquisitions)-1]:
            raw=loadmat(acquisition['source_files'][0]['path'],variable_names=['signal'])['signal'].reshape(-1)
            for second in [0,acquisition['complete_seconds']-1]:
                signal=np.array(raw[second*12000:(second+1)*12000],dtype=float)
                signal-=signal.mean()
                np.testing.assert_array_equal(psd[second,0],native_psd(signal,settings))
                _,_,z=stft(signal,fs=12000,window='hann',nperseg=240,noverlap=180,boundary=None,padded=False)
                np.testing.assert_array_equal(magnitude[offset+second],np.abs(z[1:]).astype(np.float32))
                if not np.isfinite(rgb[offset+second]).all():
                    raise ValueError('Nonfinite RGB cache')
        role=roles[acquisition['acquisition_id']]
        for second in range(acquisition['complete_seconds']):
            rows[role].append(dict(dataset='CWRU',acquisition_id=acquisition['acquisition_id'],group_id=acquisition['acquisition_id'],
                role=role,class_id=acquisition['class_id'],fs_hz=12000,channel_index=0,channel_name='DE',
                sample_id=f"CWRU|{acquisition['acquisition_id']}|second={second}|DE",segment_index=second,
                length_samples=12000,offset_samples=second*12000,psd_relative_path='psd/'+path.name))
        offset+=acquisition['complete_seconds']
        psd._mmap.close()
        acquisition.update(dataset='CWRU',role=role,psd_relative_path='psd/'+path.name)
    rgb._mmap.close()
    magnitude._mmap.close()
    (root/'STFT_magnitude.partial.npy').replace(root/'STFT_magnitude.npy')
    for role,records in rows.items():
        (directory/f'manifests/{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
    (directory/'manifests/acquisitions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in acquisitions),encoding='utf-8')
    save(directory/'settings.json',settings)
    save(directory/'READY.json',dict(variant='ISIE_style_STFT_GradCAM',observations=count,unique_acquisitions=len(acquisitions),
        source_feasibility_sha256=sha256(root/'feasibility.json'),source_code_sha256=sha256(__file__),
        STFT=dict(window='periodic Hann',samples=240,overlap_samples=180,frequency_hz=[50,6000],magnitude='abs(scipy.signal.stft), spectrum scaling'),
        image=dict(shape=[3,256,256],interpolation='bilinear align_corners=False; row zero is 50Hz',range_db=80,
                   reference='each segment peak; fixed stateless transform',colormap='matplotlib jet',normalization='2*RGB-1'),
        features='STFT linear magnitude mean, population variance, RMS, standardized third and fourth central moments',
        split_group='exact signal SHA256; duplicate aliases remain in the same acquisition',adaptation=True,formal_ISIE_reproduction=False,
        recovery='completed native PSD/RGB/STFT arrays retained; every native shape checked; first and last acquisitions replayed exactly after mmap handle closure'))
    save(Path(config['output_root'])/'splits/CWRU/splits.json',dict(repeated=feasibility['grouped_splits'],condition_holdouts=[]))
    log(phase='CWRU_preparation_recovered',observations=count,native_arrays_verified=len(acquisitions))
    return source


def image_model():
    from torch import nn
    return nn.Sequential(nn.Conv2d(3,4,9,stride=2,padding=4),nn.ReLU(),
        nn.Conv2d(4,8,9,stride=2,padding=4),nn.ReLU(),nn.MaxPool2d(4),
        nn.Conv2d(8,16,4,stride=2,padding=1),nn.ReLU(),
        nn.Conv2d(16,32,4,stride=2,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Flatten(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,32),nn.ReLU(),nn.Linear(32,4))


def train_image(corpus, roles, images, seed, config, destination):
    import torch
    from torch import nn
    setup(seed, config['threads'])
    destination.mkdir(parents=True, exist_ok=True)
    identity = dict(source_manifests=corpus.signature, roles=digest(roles), seed=seed,
                    optimizer_and_budget=config['teacher'], code_sha256=sha256(__file__),
                    adaptation=True, architecture='RGB 4/8/16/32 convolution maps; 128/32 hidden; 34636 parameters')
    if (destination/'identity.json').exists() and read(destination/'identity.json') != identity:
        raise ValueError('Image-teacher identity mismatch')
    save(destination/'identity.json',identity)
    model = image_model().cuda()
    if (destination/'complete.json').exists():
        model.load_state_dict(torch.load(destination/'best.pt', map_location='cuda', weights_only=True)['model'])
        return model
    train, val = [corpus.indices(roles, r) for r in ['TRAIN','VAL']]
    samples = corpus.role_samples(train,'TRAIN')
    optimizer = torch.optim.Adam(model.parameters(),lr=config['teacher']['learning_rate'])
    best, wait, curves = -1., 0, []
    for epoch in range(config['teacher']['epochs']):
        began = time.perf_counter()
        model.train()
        order = balanced_indices(samples, seed, epoch)
        for first in range(0,len(order),32):
            ids = train[order[first:first+32]]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(torch.from_numpy(np.array(images[ids])).cuda()),torch.from_numpy(corpus.labels[ids]).cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite ISIE-style teacher loss')
            loss.backward()
            optimizer.step()
        p = predict(model, images[val])
        metric = score(corpus.labels[val],p)
        if metric['macro_f1'] > best+1e-12:
            best, wait = metric['macro_f1'], 0
            torch.save(dict(model=model.state_dict(),epoch=epoch+1,VAL=metric),destination/'best.pt')
        else:
            wait += 1
        curves.append(dict(epoch=epoch+1,VAL=metric['macro_f1'],seconds=time.perf_counter()-began))
        save(destination/'curves.json',curves)
        log(phase='ISIE_style_epoch',seed=seed,split=destination.parent.name,**curves[-1])
        if wait >= config['teacher']['patience']:
            break
    state = torch.load(destination/'best.pt',map_location='cuda',weights_only=True)
    model.load_state_dict(state['model'])
    save(destination/'complete.json',dict(epochs=len(curves),selected_epoch=state['epoch'],VAL=state['VAL'],
        parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=sha256(destination/'best.pt'),code_sha256=sha256(__file__)))
    return model


def cam_profile(corpus, roles, images, model):
    import torch
    from torch.nn import functional as F
    from neural import discovery_indices
    selected = corpus.indices(roles,'TRAIN')[discovery_indices(corpus,roles)]
    labels = corpus.labels[selected]
    curves = []
    model.eval()
    for i in selected:
        x = torch.from_numpy(np.array(images[i:i+1])).cuda()
        activation = model[:9](x)
        logits = model[9:](activation)
        gradient = torch.autograd.grad(logits[0,corpus.labels[i]],activation)[0]
        cam = torch.relu((gradient.mean((2,3),keepdim=True)*activation).sum(1,keepdim=True))
        cam = F.interpolate(cam,size=(256,256),mode='bilinear',align_corners=False)
        curves.append(cam[0,0].sum(-1).detach().cpu().numpy())
    means = np.stack([np.mean(np.asarray(curves)[labels==k],axis=0) for k in range(4)])
    means /= np.maximum(means.max(-1,keepdims=True),1e-30)
    profile = means.mean(0)
    if profile.max() <= 0:
        raise ValueError('No Grad-CAM mass on TRAIN')
    return profile


def threshold_bands(profile, quantile):
    mask = profile >= np.quantile(profile,quantile)
    edges = np.diff(np.r_[False,mask,False].astype(int))
    bands = [[int(a),int(b)] for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]
    bands = sorted(bands,key=lambda p: (-profile[p[0]:p[1]].sum(),p[0]))[:3]
    while len(bands) < 3:
        j = max(range(len(bands)),key=lambda j: bands[j][1]-bands[j][0])
        a,b = bands.pop(j)
        if b-a < 2:
            raise ValueError('Insufficient selected pixels for three ISIE-style bands')
        mid = (a+b)//2
        bands.extend([[a,mid],[mid,b]])
    # Convert the recorded image-frequency coordinates to numeric STFT bins.
    return [[max(0,int(a*120//256)),min(120,max(int(a*120//256)+1,int(b*120//256)))]
            for a,b in sorted(bands)]


def image_features(magnitude,bands):
    rows = []
    for first in range(0,len(magnitude),64):
        blocks = []
        for a,b in bands:
            values = np.array(magnitude[first:first+64,a:b],dtype=float).reshape(min(64,len(magnitude)-first),-1)
            mean = values.mean(1)
            centered = values-mean[:,None]
            variance = np.mean(centered**2,1)
            den = np.maximum(variance,1e-30)
            blocks.append(np.stack([mean,variance,np.sqrt(np.mean(values**2,1)),
                                     np.mean(centered**3,1)/den**1.5,np.mean(centered**4,1)/den**2],axis=1))
        rows.append(np.concatenate(blocks,axis=1))
    return np.concatenate(rows)[None]


def comparison(config, split_id):
    import torch
    source = prepare(config)
    cfg = dict(config,source_root=str(source))
    corpus = Corpus(cfg,'CWRU')
    splits = read(Path(config['output_root'])/'splits/CWRU/splits.json')['repeated']
    split = next(s for s in splits if s['id']==split_id)
    roles = split['roles']
    root = Path(config['output_root'])/'CWRU'
    destination = root/'ISIE_style'/split_id
    if (destination/'summary.json').exists():
        from fresh import fresh_partition
        native_summary = root.parent/config.get('fresh_directory','fresh')/'CWRU'/split_id/'summary.json'
        if not native_summary.exists():
            fresh_partition(cfg,'CWRU',split_id)
        return
    images = np.load(root/'RGB.npy',mmap_mode='r')
    magnitude = np.load(root/'STFT_magnitude.npy',mmap_mode='r')
    candidates, models, matrices = [],{},{}
    for seed in config['teacher_seeds']:
        model = train_image(corpus,roles,images,seed,config,destination/str(seed))
        models[seed] = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        profile = cam_profile(corpus,roles,images,model)
        np.save(destination/str(seed)/'GradCAM_profile.npy',profile)
        for quantile in [.60,.70,.85,.90]:
            bands = threshold_bands(profile,quantile)
            features = image_features(magnitude,bands)
            name = f'GradCAM_{seed}_q{quantile}'
            rows = fit_grid(corpus,roles,features,'N0A0',config['C'],name)
            for row in rows:
                row.update(seed=seed,quantile=quantile,bands_STFT_indices=bands,
                           band_centers_Hz=[[50+50*a,50+50*(b-1)] for a,b in bands],family='ISIE_STFT_statistics')
            candidates.extend(rows)
            matrices[name]=features
        del model
        torch.cuda.empty_cache()
    def choose(rows):
        best=max(r['VAL'] for r in rows)
        return min((r for r in rows if r['VAL']>=best-1e-12),key=lambda r:(r['VAL_nominal_logloss'],r['C'],r['id']))
    decisions={f'single_{seed}':choose([r for r in candidates if r['seed']==seed]) for seed in models}
    decisions['portfolio']=choose(candidates)
    save(destination/'selection.json',dict(adaptation=True,split=split,candidates=[public(r) for r in candidates],
        decisions={k:public(v) for k,v in decisions.items()},source_code_sha256=sha256(__file__),
        image_specification=read(source/'data/prepared/CWRU/READY.json'),TEST_accessed_for_selection=False))
    test=corpus.indices(roles,'TEST')
    results={}
    for name,row in decisions.items():
        model,mean,std=row['model'],row['mean'],row['std']
        p=probabilities(((matrices[row['id']][0,test]-mean)/std)@model.coef_.T+model.intercept_)
        metric=score(corpus.labels[test],p)
        results[name]=dict(**public(row),TEST=metric,parameters=4*(15+1))
        np.savez_compressed(destination/(name+'_TEST.npz'),probabilities=p,sample_ids=[corpus.samples[i]['sample_id'] for i in test],
                            acquisitions=[corpus.samples[i]['acquisition_id'] for i in test],labels=corpus.labels[test])
    teacher_results={}
    for seed,state in models.items():
        model=image_model().cuda()
        model.load_state_dict(state)
        teacher_results[str(seed)]=score(corpus.labels[test],predict(model,images[test]))
        del model
    save(destination/'summary.json',dict(status='COMPLETE',split=split_id,results=results,teacher_TEST=teacher_results,
        formal_ISIE_reproduction=False,shared_observations=corpus.signature))
    log(phase='ISIE_style_complete',split=split_id,TEST=results['portfolio']['TEST']['macro_f1'])
    from fresh import fresh_partition
    fresh_partition(cfg,'CWRU',split_id)


def campaign(config):
    prepare(config)
    splits = read(Path(config['output_root'])/'splits/CWRU/splits.json')['repeated']
    for split in splits:
        comparison(config,split['id'])
