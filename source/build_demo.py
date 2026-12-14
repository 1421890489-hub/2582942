"""Build the MFE411TC local presentation demo with a retrained Random Forest.

Keep the workbook and the fitted model private. Only aggregate evaluation results
and model parameters are used in the page. No HTTP service is required.
"""
from pathlib import Path
import argparse
import base64
import gzip
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DEST = HERE.parent
SEED = 42
NUM = ["T_sat_K", "P_sat_Pa", "G_kg_m2s", "q_kW_m2", "Dh_mm", "quality"]
CAT, TARGET = "refrigerant", "h_W_m2K"
BOOK_HASH = "b730771f85f5cfc681c10ae7c1a1c0cca48422a8cbbc385910a683fafe7be354"


def measure(y, p):
    """Use the engineering tolerance and units of report Table II."""
    deviation = np.abs(p-y)
    return dict(n=len(y), mape=float(100*np.mean(deviation/y)),
                rmse=float(np.sqrt(np.mean(deviation**2))), mae=float(deviation.mean()),
                r2=float(r2_score(y, p)), hit=float(100*np.mean(deviation/y <= .30)))


def read_book(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != BOOK_HASH:
        raise ValueError("This demo is bound to the supplied workbook. Verify its SHA-256.")
    raw = pd.read_excel(path, sheet_name="All_Data", header=1, engine="openpyxl")
    frame = raw.drop_duplicates().copy()
    if frame[NUM+[CAT,TARGET]].isna().any().any() or (frame[TARGET] <= 0).any():
        raise ValueError("Missing values or nonpositive HTC would invalidate these metrics.")
    # The first split holds out 40%. The second divides it evenly.
    def partition(d, size):
        return train_test_split(d, test_size=size, stratify=d[CAT], random_state=SEED)
    train, remaining = partition(frame, .4)
    valid, test = partition(remaining, .5)
    train_keys = pd.MultiIndex.from_frame(train[NUM+[CAT]])
    shared = pd.MultiIndex.from_frame(test[NUM+[CAT]]).isin(train_keys)
    audit = dict(sha256=digest, raw=len(raw), duplicates=len(raw)-len(frame),
                 clean=len(frame), fluids=int(frame[CAT].nunique()),
                 train=len(train), validation=len(valid), test=len(test),
                 test_inputs_also_in_train=int(shared.sum()),
                 test_sources_also_in_train=int(test.source_sheet.isin(train.source_sheet).sum()))
    print("Workbook audit", audit, flush=True)
    return train, valid, test, audit


def summarise_inputs(train, all_data, label):
    """Pair T and P by working fluid. Supply marginal limits, never raw examples."""
    sub = train[train[CAT] == label]
    # Keep only saturation states with at least five training observations.
    grouped = sub.groupby(NUM[:2]).size().sort_values(ascending=False)
    states = [[float(t), float(p)] for (t,p),n in grouped.items() if n >= 5]
    if not states:
        raise ValueError(f"No supported state for {label}")
    # Centre the default on a common group and round its median settings.
    ref = sub[(sub[NUM[0]] == states[0][0]) & (sub[NUM[1]] == states[0][1])]
    diam = ref[NUM[4]].mode().iloc[0]
    ref = ref[ref[NUM[4]] == diam]
    default = [0, float(ref[NUM[2]].median()), float(ref[NUM[3]].median()),
               float(diam), float(ref[NUM[5]].median())]
    if label == "R134a":
        # This is a synthetic sweep. It does not display a measurement.
        state = min(range(len(states)), key=lambda i: abs(states[i][1]-600000))
        default = [state, 300., 15., 1.10, .25]
    bounds = [sub[NUM[2:]].min().tolist(), sub[NUM[2:]].max().tolist()]
    return dict(states=states, default=default, bounds=bounds,
                diameters=sorted(sub[NUM[4]].unique().tolist()),
                total=int((all_data[CAT] == label).sum()), training=len(sub))


def pack_forest(forest, x_test, original):
    """Pack preorder tree instructions and verify traversal against scikit-learn.

    A zero opcode returns a leaf mean. Otherwise the low byte stores the
    one-based feature number. Upper bits skip to the right subtree. The
    left child always follows its parent in scikit-learn's preorder layout.
    """
    offsets, codes, values, start = [], [], [], 0
    for tree in forest.estimators_:
        t = tree.tree_
        leaf = t.children_left < 0
        i = np.arange(t.node_count)
        assert np.all(t.children_left[~leaf] == i[~leaf]+1)
        assert t.n_node_samples[leaf].min() >= 2
        code = np.where(leaf, 0, (t.children_right-i)*256 + t.feature+1)
        # sklearn casts features to float32. Round thresholds down to maintain
        # exactly the same <= branch even for values on split boundaries.
        threshold = t.threshold.astype(np.float32)
        high = threshold.astype(float) > t.threshold
        threshold[high] = np.nextafter(threshold[high], np.float32(-np.inf))
        value = np.where(leaf, t.value[:,0,0].astype(np.float32), threshold)
        offsets.append(start)
        codes.append(code.astype("<u4"))
        values.append(value.astype("<f4"))
        start += t.node_count
    code, value = np.concatenate(codes), np.concatenate(values)
    # Replay every test prediction with the portable representation.
    x = x_test.astype(np.float32)
    total = np.zeros(len(x))
    for root in offsets:
        ix = np.full(len(x), root, dtype=np.int32)
        while True:
            active = np.flatnonzero(code[ix])
            if not len(active):
                break
            node = ix[active]
            op = code[node]
            left = x[active,(op & 255)-1] <= value[node]
            ix[active] += np.where(left, 1, op >> 8).astype(np.int32)
        total += value[ix]
    gap = float(np.max(np.abs(original - total/len(offsets))))
    if gap >= .005:
        raise RuntimeError(f"Portable forest differs from scikit-learn by {gap}")
    binary = np.asarray(offsets,dtype="<u4").tobytes()+code.tobytes()+value.tobytes()
    return base64.b64encode(gzip.compress(binary, compresslevel=6, mtime=0)).decode(), gap, start


def train_model(book):
    train, valid, test, audit = read_book(book)
    scaler = StandardScaler().fit(train[NUM])
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(train[[CAT]])
    def transform(df):
        return np.column_stack([scaler.transform(df[NUM]),encoder.transform(df[[CAT]])])
    xs = [transform(df) for df in (train,valid,test)]
    ys = [df[TARGET].to_numpy() for df in (train,valid,test)]
    # Reconstruct the report's forest from its stated protocol and rounded scores.
    # The original script and hyperparameters were not supplied. This replay is
    # not an independent evaluation or a new model-selection experiment.
    forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                   n_jobs=4, random_state=SEED)
    models = {"Mean":DummyRegressor(strategy="mean"),"Ridge":Ridge(alpha=1.0),
              "RF":forest}
    scores = {}
    for name, model in models.items():
        model.fit(xs[0],ys[0])
        if name == "RF":
            # Reduce leaf means in a fixed tree order for repeatable JSON output.
            model.set_params(n_jobs=1)
        scores[name] = {key:measure(ys[i],model.predict(xs[i]))
                        for key,i in [("validation",1),("test",2)]}
        print(name, scores[name], flush=True)
    predict = forest.predict(xs[2])
    labels = encoder.categories_[0].tolist()
    combined = pd.concat([train,valid,test])
    fluids = {}
    for label in labels:
        use = (test[CAT] == label).to_numpy()
        fluids[label] = summarise_inputs(train,combined,label)
        fluids[label]["test"] = measure(ys[2][use], predict[use])
    # Shuffle the whole one-hot block together for the categorical feature.
    rng = np.random.default_rng(SEED)
    importance = []
    for i in range(7):
        changes = []
        cols = [i] if i < 6 else list(range(6,xs[2].shape[1]))
        for _ in range(5):
            modified = xs[2].copy()
            modified[:,cols] = modified[rng.permutation(len(modified))][:,cols]
            changes.append(measure(ys[2],forest.predict(modified))["mape"]-scores["RF"]["test"]["mape"])
        importance.append(float(np.mean(changes)))
    print("Importance", importance, flush=True)
    packed, error, nodes = pack_forest(forest, xs[2], predict)
    report = dict(audit=audit, seed=SEED, scores=scores,
                  per_fluid={label:v["test"] for label,v in fluids.items()},
                  importance_pp=dict(zip(NUM+[CAT],importance)), trees=len(forest.estimators_),
                  min_samples_leaf=forest.min_samples_leaf, max_export_error=error,
                  versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                numpy=np.__version__,pandas=pd.__version__))
    meta = dict(audit=audit, scores=scores, fluids=fluids, classes=labels,
                means=scaler.mean_.tolist(), scales=scaler.scale_.tolist(),
                importance=importance, nodes=nodes, trees=len(forest.estimators_))
    print("Maximum export discrepancy", error, flush=True)
    return dict(report=report, meta=meta, packed=packed)


def publish(bundle):
    source = (HERE/"interface.html").read_text(encoding="utf-8")
    source = source.replace("__STYLE__", (HERE/"style.css").read_text(encoding="utf-8"))
    source = source.replace("__APP__", (HERE/"app.js").read_text(encoding="utf-8"))
    if source.count("__DEMO_META__") != 1 or source.count("__FOREST_DATA__") != 1:
        raise ValueError("The template is missing one of its data slots.")
    output = source.replace("__DEMO_META__",json.dumps(bundle["meta"], allow_nan=False))
    output = output.replace("__FOREST_DATA__",bundle["packed"])
    (DEST/"HTC_Demo.html").write_text(output, encoding="utf-8",newline="\n")
    (HERE/"verification.json").write_text(json.dumps(bundle["report"], indent=2),
                                         encoding="utf-8",newline="\n")
    print("Saved", DEST/"HTC_Demo.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book",type=Path,default=DEST.parent/"kechengziyuan"/"boiling_data.xlsx")
    parser.add_argument("--cache",type=Path,help="Optional private build cache outside the source folder")
    parser.add_argument("--template-only",action="store_true",help="Bundle from an existing private cache")
    args = parser.parse_args()
    if args.template_only:
        if not args.cache:
            parser.error("--template-only needs --cache")
        bundle = json.loads(args.cache.read_text(encoding="utf-8"))
    else:
        with threadpool_limits(limits=1):
            bundle = train_model(args.book)
        if args.cache:
            args.cache.write_text(json.dumps(bundle),encoding="utf-8")
    publish(bundle)

