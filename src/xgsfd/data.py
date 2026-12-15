"""Read frozen acquisition roles and relocated PSD, preserving original IDs."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import struct
import zipfile
import numpy as np
from .io import read, contained


def mapped_npz(path):
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo('psd.npy')
        if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
            raise ValueError('Expected stored, unencrypted PSD member')
        with archive.open(info) as stream:
            version = np.lib.format.read_magic(stream)
            reader = { (1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0 }[version]
            shape, fortran, dtype = reader(stream)
            header = stream.tell()
    with Path(path).open('rb') as stream:
        stream.seek(info.header_offset)
        local = stream.read(30)
    if local[:4] != b'PK\x03\x04' or dtype.hasobject:
        raise ValueError('Invalid PSD array')
    name_size, extra_size = struct.unpack_from('<HH', local, 26)
    return np.memmap(path, mode='r', dtype=dtype, shape=shape,
                     offset=info.header_offset+30+name_size+extra_size+header,
                     order='F' if fortran else 'C')


class Dataset:
    def __init__(self, root, dataset, role):
        if role not in ('TRAIN', 'VAL', 'TEST'):
            raise ValueError('Unknown role')
        self.root, self.dataset, self.role = Path(root), dataset, role
        self.directory = contained(root, f'data/prepared/{dataset}')
        self.settings = read(self.directory / 'settings.json')
        with (self.directory / 'manifests' / f'{role}.jsonl').open(encoding='utf-8-sig') as stream:
            native = [json.loads(line) for line in stream if line.strip()]
        groups = defaultdict(list)
        for row in native:
            if row['role'] != role or row['dataset'] != dataset:
                raise ValueError('Role or dataset mismatch')
            groups[row['acquisition_id'], row['segment_index']].append(row)
        self.groups, self.samples = [], []
        channels = len(self.settings['channels'])
        for (acquisition, second), rows in groups.items():
            rows.sort(key=lambda row: row['channel_index'])
            if [r['channel_index'] for r in rows] != list(range(channels)):
                raise ValueError('Channels are missing or duplicated')
            if len({(r['offset_samples'], r['length_samples'], r['class_id']) for r in rows}) != 1:
                raise ValueError('Channels are not synchronous')
            sample = dict(rows[0])
            if channels > 1:
                sample['sample_id'] = f'{dataset}|{acquisition}|second={second}|all_channels'
            self.groups.append(rows)
            self.samples.append(sample)
        if len({r['sample_id'] for r in self.samples}) != len(self.samples):
            raise ValueError('Duplicate physical observations')

    @lru_cache(maxsize=1)
    def acquisition(self, filename):
        path = contained(self.directory / 'psd', filename)
        return mapped_npz(path) if path.suffix == '.npz' else np.load(path, mmap_mode='r', allow_pickle=False)

    def psd(self, index, channels=None):
        rows = self.groups[index]
        channels = range(len(rows)) if channels is None else channels
        output = {}
        for channel in channels:
            row = rows[channel]
            filename = Path(row['psd_relative_path'].replace('\\', '/')).name
            array = self.acquisition(filename)
            result = np.asarray(array[row['segment_index'], channel, :self.settings['frequency_bins'], :])
            if result.shape != (self.settings['frequency_bins'], 5):
                raise ValueError('PSD shape mismatch')
            output[channel] = result
        return output

    def __len__(self):
        return len(self.samples)
