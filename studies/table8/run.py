"""Regenerate the three-dataset Table VIII baselines from allowed source waveforms."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"studies/cwru")]

import additional_baselines as additional
import kaist_baselines as kaist
import l1_grid_audit as grid
import l1_sensitivity as sensitivity
import numpy as np
from scipy.io import loadmat

from common import read, save, sha256, split_rows
from xgsfd.io import contained
from xgsfd.signal import native_psd


DATASETS = ("MD-CF", "KAIST", "MAFAULDA")


def load_native(dataset, path, config, seconds):
    fs = config["fs_hz"]
    if dataset == "MD-CF":
        wave = loadmat(path,variable_names=["Data"])["Data"].reshape(-1,1)
    elif dataset == "KAIST":
        signal = loadmat(path, variable_names=["Signal"], simplify_cells=True)["Signal"]
        if not np.isclose(signal["x_values"]["increment"], 1/fs):
            raise ValueError(f"Unexpected sampling rate: {path}")
        wave = signal["y_values"]["values"]
    else:
        wave = np.loadtxt(path,delimiter=",",usecols=range(1,7))
    channels = len(config["channels"])
    if wave.ndim!=2 or wave.shape[1]!=channels or len(wave)<seconds*fs or not np.isfinite(wave).all():
        raise ValueError(f"Invalid native waveform: {path}")
    if dataset!="MAFAULDA" and len(wave)!=seconds*fs:
        raise ValueError(f"Unexpected number of physical seconds: {path}")
    raw = wave[:seconds*fs].reshape(seconds,fs,channels)
    result = np.empty((seconds,channels,config["frequency_bins"],5),dtype=np.float32)
    for second, samples in enumerate(raw):
        for channel, values in enumerate(samples.T):
            result[second,channel] = native_psd(values,config)
    return result


def spectrum_hash(array):
    with io.BytesIO() as stream:
        np.save(stream,array,allow_pickle=False)
        return hashlib.sha256(stream.getbuffer()).hexdigest()


def splits_for(dataset, parents):
    if dataset=="KAIST":
        contract = read(kaist.CONFIG)
        seeds,folds,fraction = contract["datasets"][dataset]["split_seeds"],contract["folds"],contract["validation_fraction"]
    else:
        seeds,folds,fraction,_,_ = additional.split_protocol(dataset)
    return [fold for seed in seeds for fold in split_rows(parents,seed,folds,fraction)]


def reconstruct(dataset, root, output, first_only=False):
    if not root.is_dir():
        raise FileNotFoundError(root)
    with (ROOT/"evidence/splits"/f"{dataset.lower()}.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    manifest=read(ROOT/"manifests/data.json")
    settings=manifest["datasets"][dataset]["settings"]
    entries={r["sha256"]:Path(r["path"]).name for r in manifest["files"] if f"/{dataset}/psd/" in r["path"]}
    required = rows[:1] if first_only else rows
    if not first_only:
        output.mkdir(parents=True,exist_ok=False)
        partial=output/"mean_psd.partial.npy"
        mean=np.lib.format.open_memmap(partial,mode="w+",dtype=np.float64,
            shape=(sum(int(r["seconds"]) for r in rows),len(settings["channels"]),settings["frequency_bins"]))
    parents=[];begin=0
    for record in required:
        path=contained(root,record["source_file"])
        if sha256(path)!=record["sha256"]:
            raise ValueError(f"Source bytes differ from the manifest: {path}")
        seconds=int(record["seconds"])
        psd=load_native(dataset,path,settings,seconds)
        item=dict(acquisition_id=record["acquisition_id"],class_id=int(record["class_id"]),start=begin,
                  stop=begin+seconds,raw_sha256=record["sha256"])
        if dataset!="MAFAULDA":
            digest=spectrum_hash(psd)
            if digest not in entries:
                raise ValueError(f"Prepared native spectrum differs from the reference file: {path}")
            item.update(frozen_psd_sha256=digest,frozen_psd_path=entries[digest])
        if first_only:
            print(f"{dataset}: verified {path.name}; native PSD shape {psd.shape}")
            return
        mean[begin:begin+seconds]=psd.astype(np.float64).mean(axis=-1)
        parents.append(item)
        begin+=seconds
    if dataset!="MAFAULDA" and {x["frozen_psd_sha256"] for x in parents}!=set(entries):
        raise ValueError(f"{dataset}: original native spectrum inventory is incomplete")
    folds=splits_for(dataset,parents)
    for r in rows:
        for fold in folds:
            if r[fold["id"]]!=fold["roles"][r["acquisition_id"]]:
                raise ValueError(f"{r['acquisition_id']}: reconstructed roles differ")
    mean.flush()
    mean._mmap.close()
    partial.rename(output/"mean_psd.npy")
    save(output/"splits.json",folds)
    save(output/"reconstruction.json",dict(status="COMPLETE",dataset=dataset,acquisitions=parents,
        grouped_folds=len(folds),physical_seconds=begin,settings=settings,cache_sha256=sha256(output/"mean_psd.npy"),
        splits_sha256=sha256(output/"splits.json"),data_manifest_sha256=sha256(ROOT/"manifests/data.json"),
        split_config_sha256=sha256(kaist.CONFIG),historical_fold_file_available=False))


def configure(output):
    kaist.OUTPUT=output/"base/KAIST"
    additional.OUTPUT={name:output/"base"/name for name in ("MD-CF","MAFAULDA")}
    additional.PREPARED={name:output/"native"/name for name in ("MD-CF","MAFAULDA")}
    sensitivity.HOME=output/"l1-initial-extension"
    grid.OUT=output/"l1-final-grid"


def baseline(dataset):
    if dataset=="KAIST":
        path=kaist.OUTPUT
        if not (path/"preflight.json").exists():
            kaist.preflight(path)
        if not (path/"selection_lock.json").exists():
            kaist.fit(path)
        if not (path/"summary.json").exists():
            kaist.evaluate(path)
    else:
        path=additional.OUTPUT[dataset]
        data=additional.Inputs(dataset)
        if not (path/"selection_lock.json").exists():
            additional.preflight(dataset,data)
            additional.fit(dataset,data,path)
        if not (path/"summary.json").exists():
            additional.evaluate(dataset,data,path)


def verify_refit(output):
    expected = read(ROOT / "evidence/table8/source.json")
    for dataset, reference in expected.items():
        with (ROOT / "evidence/splits" / f"{dataset.lower()}.csv").open(encoding="utf-8", newline="") as stream:
            acquisition_ids = np.asarray([row["acquisition_id"] for row in csv.DictReader(stream)])
        base = output / "base" / dataset
        final = grid.OUT / dataset
        report = read(final / "summary.json")
        lock_path = final / "selection_lock.json"
        final_predictions = final / "predictions.npz"
        if report["selection_lock_sha256"] != sha256(lock_path) or report["predictions_sha256"] != sha256(final_predictions):
            raise ValueError(f"{dataset}: final L1 outputs do not match their recorded hashes")
        selections = read(lock_path)["selections"]
        for row in reference["l1_choices"]:
            fold = row["fold"]
            fitted = grid.verified_fold(final / fold, selections[fold])["choice"]
            if (fitted["alpha_fraction"], fitted["dimension"]) != (row["lambda_fraction"], row["active_bins"]):
                raise ValueError(f"{dataset}/{fold}: the frozen L1 choice changed")
        archive = ROOT / "evidence/table8" / f"{dataset.lower()}.npz"
        with (np.load(archive, allow_pickle=False) as recorded,
              np.load(base / "predictions.npz", allow_pickle=False) as bands,
              np.load(final_predictions, allow_pickle=False) as l1):
            for result in (bands, l1):
                for key in ("labels", "repetition_seeds"):
                    np.testing.assert_array_equal(result[key], recorded[key])
                np.testing.assert_array_equal(result["acquisitions"], acquisition_ids[recorded["acquisition_index"]])
            for method in reference["scores"]:
                p = l1["probabilities"] if method == "full_psd_l1" else bands[method]
                np.testing.assert_array_equal(p.argmax(-1), recorded[method], err_msg=f"{dataset}/{method}")
        np.testing.assert_allclose(report["macro_f1_percent"], 100 * reference["scores"]["full_psd_l1"], atol=1e-10, rtol=0)
        if (report["active_bins"][1] != reference["l1_active_bins_median"]
                or report["new_boundary_folds"] != reference["l1_boundary_fold_count"]):
            raise ValueError(f"{dataset}: L1 feature and boundary summaries differ")
        print(dataset, "OOF labels and 18 locked L1 selections verified", report["macro_f1_percent"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("spot-check","prepare","all","verify-refit"))
    parser.add_argument("--md-cf",type=Path)
    parser.add_argument("--kaist",type=Path)
    parser.add_argument("--mafaulda",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    configure(output)
    if args.stage=="verify-refit":
        verify_refit(output)
        return
    paths={name:path for name,path in zip(DATASETS,(args.md_cf,args.kaist,args.mafaulda)) if path}
    if args.stage=="all" and len(paths)!=3 or not paths:
        parser.error("Full reproduction requires all three source roots. A spot check needs at least one.")
    for dataset, path in paths.items():
        destination=kaist.OUTPUT if dataset=="KAIST" else additional.PREPARED[dataset]
        if args.stage=="spot-check" or not (destination/"reconstruction.json").exists():
            reconstruct(dataset,path.resolve(strict=True),destination,args.stage=="spot-check")
    if args.stage in ("spot-check","prepare"):
        return
    for dataset in DATASETS:
        baseline(dataset)
    for dataset in DATASETS:
        if not (sensitivity.HOME/dataset/"selection_lock.json").exists():
            sensitivity.fit(dataset)
    if not all((sensitivity.HOME/dataset/"summary.json").is_file() for dataset in DATASETS):
        sensitivity.evaluate()
    for dataset in DATASETS:
        if not (grid.OUT/dataset/"selection_lock.json").exists():
            grid.freeze(dataset)
    if not all((grid.OUT/dataset/"summary.json").is_file() for dataset in DATASETS):
        grid.evaluate()
    verify_refit(output)


if __name__=="__main__":
    main()
