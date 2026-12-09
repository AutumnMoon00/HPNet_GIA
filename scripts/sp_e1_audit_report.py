"""Post-fit E1-00 diagnostics on the audited fixed partition."""
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ABC_data_preparation.create_superpoint_dataset import PRIMITIVE_NAMES
from ABC_data_preparation.validate_superpoint_dataset import read_validated_file
from dataloader.SuperpointABCDataset import make_object
from scripts.sp_e0_data import Records
from utils.sp_feature_cache import read_cache, transform
from utils.sp_geometric_features import NAMES


def benchmark(out, cfg, records, scaler):
    timings = []
    for row in records:
        oid = row["object_id"]
        if oid not in cfg["replay_ids"]:
            continue
        baseline = Records(cfg, row["split"], [oid])
        start = perf_counter()
        sample = baseline[0]
        cold = perf_counter()-start
        start = perf_counter()
        baseline[0]
        warm = perf_counter()-start
        combined = Records(cfg, row["split"], [oid])
        start = perf_counter()
        other = combined[0]
        raw = read_cache(row["path"], json.loads(row["identity"]), row["payload_sha256"])["sp_geom_raw"]
        geometry = transform(raw, scaler)
        total = perf_counter()-start
        memo = {oid:geometry}
        start = perf_counter()
        combined[0], memo[oid]
        warm_total = perf_counter()-start
        for key in sample:
            np.testing.assert_array_equal(sample[key], other[key])
        timings.append([oid,row["nodes"],row["seconds"],cold,warm,total,warm_total])
    with (out/"timings.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["object_id","nodes","source_through_cache_seconds","e0_first_read_s",
                         "e0_in_memory_s","e0_plus_validated_sidecar_transform_s","combined_in_memory_s"])
        writer.writerows(timings)


def describe(out, cfg, records):
    figures, examples = out/"figures", out/"examples"
    figures.mkdir(exist_ok=True)
    examples.mkdir(exist_ok=True)
    found = set()
    with (figures/"distributions.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split","group","value","nodes","channel","min","p05","median","p95","max"])
        hist, axes = plt.subplots(3, 3, figsize=(13,9))
        bins = {}
        for split in ("train", "val"):
            features, categories, pure, sizes = [], [], [], []
            for row in records:
                if row["split"] != split:
                    continue
                identity = json.loads(row["identity"])
                raw = read_cache(row["path"], identity, row["payload_sha256"])["sp_geom_raw"]
                data = read_validated_file(Path(identity["prepared"]), original_path=Path(identity["original"]),
                                           allow_invalid_params=True)
                sample = make_object(data)
                size, kind, purity = sample["sp_size"], sample["sp_type_gt"], sample["sp_purity"]
                categories.append(kind)
                pure.append(purity == 1)
                sizes.append(size)
                features.append(raw)
                criteria = {name:kind == k for k,name in ((1,"plane"),(3,"cone"),(4,"cylinder"),(5,"sphere"))}
                criteria.update(spline=np.isin(kind,[0,2,6,7,8,9]), small=size <= 10,
                                large=size > 100, impure=(purity < 1) & (purity > 0))
                for label, eligible in criteria.items():
                    if label in found or not eligible.any():
                        continue
                    idx = int(np.flatnonzero(eligible)[0])
                    members = data["point2sp"] == idx
                    xyz = data["points"][members]
                    np.savez(examples/f"{label}.npz", points=xyz, normals=data["unit_normals"][members],
                             feature=raw[idx], names=NAMES, split=split, object_id=row["object_id"],
                             node=idx, primitive=kind[idx], purity=purity[idx])
                    fig = plt.figure(figsize=(4,4))
                    ax = fig.add_subplot(projection="3d")
                    ax.scatter(*xyz.T, s=4)
                    ax.set_title(f"{label} · {row['object_id']} node {idx} · {len(xyz)} points")
                    fig.savefig(examples/f"{label}.png")
                    plt.close(fig)
                    found.add(label)
            raw = np.concatenate(features)
            category, purity, size = map(np.concatenate,(categories,pure,sizes))
            support = np.digitize(size, [2, 11, 101])
            groups = {"all":{"all":slice(None)}, "support":{v:support==k for k,v in
                      enumerate(("1","2-10","11-100","101+"))}, "eligible_purity":{"pure":purity,"impure_or_unassigned":~purity},
                      "eligible_majority_type":{f"{k} {PRIMITIVE_NAMES.get(k,'unknown')}":category==k
                                                for k in np.unique(category)}}
            for group, values in groups.items():
                for label, keep in values.items():
                    subset = raw[keep]
                    if not len(subset):
                        continue
                    quantiles = np.quantile(subset,[0,.05,.5,.95,1],axis=0)
                    for name, stats in zip(NAMES, quantiles.T):
                        writer.writerow([split,group,label,len(subset),name,*stats])
            for i, ax in enumerate(axes.flat):
                if split == "train":
                    bins[i] = np.histogram_bin_edges(raw[:,i],bins=50)
                edges = bins[i]
                if raw[:,i].min() < edges[0]:
                    edges = np.r_[raw[:,i].min(), edges]
                if raw[:,i].max() > edges[-1]:
                    edges = np.r_[edges, raw[:,i].max()]
                counts, edges = np.histogram(raw[:,i],bins=edges)
                np.savetxt(figures/f"{split}_{NAMES[i]}_hist.csv",np.column_stack((edges[:-1], edges[1:], counts)),
                           delimiter=",",header="left,right,nodes",comments="")
                ax.stairs(counts/len(raw),edges,label=split)
                ax.set_title(NAMES[i])
            if split == "train":
                with np.errstate(divide="ignore", invalid="ignore"):
                    corr = np.corrcoef(raw.T)
                np.savetxt(figures/"train_correlations.csv",corr,delimiter=",",header=",".join(NAMES),comments="")
                fig, ax = plt.subplots(figsize=(8,7))
                im = ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
                ax.set_xticks(range(9),labels=NAMES,rotation=70)
                ax.set_yticks(range(9),labels=NAMES)
                fig.colorbar(im)
                fig.tight_layout()
                fig.savefig(figures/"train_correlations.png")
                plt.close(fig)
                sample = raw[np.linspace(0,len(raw)-1,min(len(raw),20000),dtype=int)]
                fig, pair = plt.subplots(1,2,figsize=(10,4))
                extent = np.sqrt(sample[:,:3].sum(axis=1))
                np.savetxt(figures/"train_scatter.csv",np.column_stack((sample[:,7],sample[:,6],sample[:,8],extent)),
                           delimiter=",",header="normal_var_rad,surface_variation,log_point_count,rms_extent",comments="")
                for ax,x,y,xname,yname in [(pair[0],sample[:,7],sample[:,6],NAMES[7],NAMES[6]),
                                           (pair[1],sample[:,8],extent,NAMES[8],"RMS extent")]:
                    ax.scatter(x,y,s=2,alpha=.25)
                    ax.set(xlabel=xname,ylabel=yname)
                fig.tight_layout()
                fig.savefig(figures/"train_scatter.png")
                plt.close(fig)
        axes.flat[0].legend()
        hist.tight_layout()
        hist.savefig(figures/"channel_histograms.png")
        plt.close(hist)
