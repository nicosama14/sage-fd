"""Recreate the paper's Table XIV from the CWRU drive-end signals."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.io import loadmat, savemat

from common import read, save, split_rows
from cwru import campaign
from refinement import evaluate_partition
from resolution import freeze
from xgsfd.metrics import score


def drive_end(raw, group):
    for member in group["members"]:
        prepared = raw / member["prepared_path"]
        provider = raw / f"{member['provider_id']}.mat"
        if prepared.is_file():
            name = "signal"
            data = loadmat(prepared, variable_names=[name], simplify_cells=True)
        elif provider.is_file():
            name = member["provider_channel"]
            data = loadmat(provider, variable_names=[name], simplify_cells=True)
        else:
            continue
        if name not in data:
            raise ValueError(f"Drive-end variable {name} is missing for {member['provider_id']}.mat")
        # The shared corpus was standardized to float32 before computing its identity.
        signal = np.ascontiguousarray(data[name], dtype="<f4")
        digest = hashlib.sha256(np.ascontiguousarray(signal, dtype="<f8").tobytes()).hexdigest()
        if signal.shape != (group["samples"],) or digest != group["signal_sha256"]:
            raise ValueError(f"Drive-end signal identity differs for CWRU record {member['provider_id']}")
        return signal
    raise FileNotFoundError(f"Supply one source for group {group['acquisition_id']} ({group['members']})")


def prepare_source(raw_root, destination, config, protocol):
    directory = destination / "normalized_inputs"
    directory.mkdir(parents=True, exist_ok=True)
    groups = []
    for group in protocol["groups"]:
        signal = drive_end(raw_root, group)
        path = directory / (group["signal_sha256"] + ".mat")
        if not path.exists():
            savemat(path, {"signal": signal})
        else:
            stored = loadmat(path, variable_names=["signal"])["signal"].ravel()
            np.testing.assert_array_equal(signal, stored)
        record = {key:value for key,value in group.items() if key!="members"}
        groups.append(dict(record, source_files=[dict(path=str(path), aliases=group["members"])]))
    splits = split_rows(groups,config["split_seeds"][0],config["outer_folds"],
                        config["inner_validation_fraction"])
    if splits != protocol["splits"]:
        raise ValueError("Reconstructed group assignments differ from the archived folds")
    if len(groups)!=64 or sum(r["complete_seconds"] for r in groups)!=740:
        raise ValueError("The reconstructed study must have 64 groups and 740 seconds")
    save(destination/"CWRU/feasibility.json",dict(status="VERIFIED_SOURCE_INPUT",acquisitions=groups,
                                                       grouped_splits=splits))
    return splits


def aggregate(destination, splits, resolution, native_methods):
    methods = ["ISIE_style", *native_methods]
    report, canonical_ids, canonical_labels = {}, None, None
    for method in methods:
        rows = []
        for fold in splits:
            split = fold["id"]
            native=destination/resolution["destination_directory"]/"resolution/CWRU"/split
            image=destination/"CWRU/ISIE_style"/split
            left,right=read(image/"selection.json"),read(native/"selection.json")
            if (left["TEST_accessed_for_selection"] or right["TEST_used_for_selection"]
                    or left["split"]["roles"]!=right["source"]["roles"]):
                raise ValueError(f"Unmatched roles for {split}")
            path = image/"portfolio_TEST.npz" if method=="ISIE_style" else Path(
                read(native/"summary.json")["results"][method]["prediction_file"])
            with np.load(path,allow_pickle=False) as arrays:
                p=arrays["probabilities"]
                rows.append((p[0] if p.ndim==3 else p,arrays["sample_ids"],arrays["labels"],arrays["acquisitions"]))
        probs,ids,labels,acquisitions=(np.concatenate(parts) for parts in zip(*rows))
        order=np.argsort(ids)
        if len(set(ids))!=740 or len(set(acquisitions))!=64:
            raise ValueError(f"Incomplete OOF coverage for {method}")
        if canonical_ids is None:
            canonical_ids,canonical_labels=ids[order],labels[order]
        else:
            np.testing.assert_array_equal(canonical_ids,ids[order])
            np.testing.assert_array_equal(canonical_labels,labels[order])
        report[method]=score(labels,probs)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--prepare-only",action="store_true")
    args=p.parse_args()
    out=args.output.resolve()
    protocol=read(Path(__file__).with_name("protocol.json"))
    config=dict(protocol["teacher_campaign"],output_root=str(out),source_root=str(out/"CWRU/corpus"))
    resolution=protocol["resolution"]
    splits=prepare_source(args.raw_root.resolve(strict=True),out,config,read(ROOT/"evidence/cwru/inputs.json"))
    print(f"Verified {len(splits)} acquisition folds with 64 physical groups and 740 seconds.",flush=True)
    if args.prepare_only:
        return
    campaign(config)
    for fold in splits:
        freeze(config,resolution,fold["id"])
    for fold in splits:
        evaluate_partition(config,resolution,"resolution","CWRU",fold["id"])
    actual=aggregate(out,splits,resolution,protocol["native_methods"])
    expected=read(ROOT/"evidence/cwru/comparison.json")
    result={name:dict(result,paper_percent=expected[name]["expectation_percent"],
                      agrees_at_paper_precision=round(100*result["macro_f1"],2)==expected[name]["expectation_percent"])
            for name,result in actual.items()}
    save(out/"table14.json",result)
    for name,row in result.items():
        print(name,f"{100*row['macro_f1']:.4f}%",f"paper {row['paper_percent']:.2f}%",flush=True)


if __name__=="__main__":
    main()
