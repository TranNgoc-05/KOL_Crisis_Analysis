"""Validated joins for IE403 v1. Split CSVs define the model inputs."""
from pathlib import Path
import pandas as pd


def indexed(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "sample_uid" not in frame:
        raise ValueError(f"{path}: missing sample_uid")
    if frame.sample_uid.str.strip().eq("").any() or frame.sample_uid.duplicated().any():
        raise ValueError(f"{path}: blank or duplicate sample_uid")
    return frame.set_index("sample_uid")


def align(frame, ids, path):
    missing = ids.difference(frame.index)
    extra = frame.index.difference(ids)
    if len(missing) or len(extra):
        raise ValueError(f"{path}: missing {len(missing)}, extra {len(extra)} IDs")
    return frame.loc[ids]


def read_split(directory, split):
    if split not in ("train", "validation"):
        raise ValueError(split)
    folder = Path(directory)
    path = folder / f"{split}.csv"
    rows = indexed(path)
    manifest = indexed(folder.parent / "split_manifest.csv")
    selected = manifest.split.eq(split) & manifest.eligible.str.lower().eq("true")
    meta = align(manifest.loc[selected], rows.index, path)
    source = folder.parents[2] / "preprocessed" / f"{folder.name}_9442.csv"
    raw = indexed(source).reindex(rows.index)
    for field in ("label", "label_source"):
        expected = meta[field].str.strip().str.lower()
        if not raw[field].str.strip().str.lower().eq(expected).all():
            raise ValueError(f"{source}: inconsistent {field}")
        if field == "label" and not rows.label.str.lower().eq(expected).all():
            raise ValueError(f"{path}: label mismatch")
    counts = meta.label_source.value_counts().to_dict()
    expected_counts = {"human": 4706, "gemini-3.8-flash": 1799} if split == "train" else {"human": 1101}
    if counts != expected_counts:
        raise ValueError(f"{path}: unexpected v1 sources {counts}")
    if not meta.event_type.isin(["drama", "positive"]).all() or raw.KOL_name.str.strip().eq("").any():
        raise ValueError(f"{path}: invalid event or KOL")
    rows["kol_name"] = raw.KOL_name
    return rows.join(meta[["label_source", "event_type", "event_id"]]).reset_index()


def predictions(path, validation):
    reference = validation.set_index("sample_uid")
    frame = align(indexed(path), reference.index, path)
    for key in ("y_true", "y_pred"):
        frame[key] = frame[key].str.strip().str.lower()
        if not frame[key].isin(["negative", "neutral", "positive"]).all():
            raise ValueError(f"{path}: invalid {key}")
    if not frame.y_true.eq(reference.label.str.lower()).all():
        raise ValueError(f"{path}: y_true mismatch")
    return frame.reset_index()
