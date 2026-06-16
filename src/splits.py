from __future__ import annotations

from sklearn.model_selection import train_test_split


def _split_sample_ids(frame, test_size: float, seed: int) -> tuple[list[str], list[str]]:
    sample_ids = frame["sample_id"].tolist()
    labels = frame["binary_label"].tolist() if "binary_label" in frame.columns else None
    class_count = len(set(labels)) if labels is not None else 0

    if labels is not None and class_count > 0 and len(sample_ids) < class_count * 2:
        return sorted(sample_ids), []

    resolved_test_size = test_size
    if isinstance(test_size, float) and labels is not None:
        requested = int(round(len(sample_ids) * test_size))
        if requested < class_count:
            resolved_test_size = class_count

    if isinstance(resolved_test_size, int) and labels is not None:
        if resolved_test_size >= len(sample_ids):
            raise ValueError("test split size must be smaller than total sample count")
        if len(sample_ids) - resolved_test_size < class_count:
            raise ValueError("train split size must preserve at least one sample per class")

    train_ids, test_ids = train_test_split(
        sample_ids,
        test_size=resolved_test_size,
        stratify=labels,
        random_state=seed,
    )
    return sorted(train_ids), sorted(test_ids)


def build_protocol_b_split(frame, target_domain, source_domains, seed):
    public_real = frame.loc[~frame["is_patient"]]
    if "cohort" in public_real.columns:
        public_real = public_real.loc[public_real["cohort"] == "public_real"]

    source = public_real.loc[public_real["pathogen"].isin(source_domains)]
    target = public_real.loc[public_real["pathogen"] == target_domain]

    source_train, source_val = _split_sample_ids(source, test_size=0.2, seed=seed)
    target_adapt, target_test = _split_sample_ids(target, test_size=0.2, seed=seed)

    return {
        "source_train": source_train,
        "source_val": source_val,
        "target_adapt": target_adapt,
        "target_test": target_test,
    }


def build_protocol_d_split(frame, pathogen):
    patient = frame.loc[frame["is_patient"] & (frame["pathogen"] == pathogen)]
    return {"patient_external": sorted(patient["sample_id"].tolist())}


def build_protocol_a_split(frame, pathogen, seed):
    """Protocol A: within-pathogen closed-set classification baseline.

    Uses only public-real samples from a single pathogen.
    Default split: 60 % train / 20 % val / 20 % test, stratified.
    Falls back to 80 / 20 train/test when samples are too scarce.
    """
    public_real = frame.loc[~frame["is_patient"]]
    if "cohort" in public_real.columns:
        public_real = public_real.loc[public_real["cohort"] == "public_real"]

    pathogen_frame = public_real.loc[public_real["pathogen"] == pathogen]
    if len(pathogen_frame) == 0:
        raise ValueError(f"no public_real samples found for pathogen: {pathogen}")

    train_val_ids, test_ids = _split_sample_ids(pathogen_frame, test_size=0.2, seed=seed)

    if len(train_val_ids) >= 4:
        train_val_frame = pathogen_frame.loc[pathogen_frame["sample_id"].isin(train_val_ids)]
        try:
            train_ids, val_ids = _split_sample_ids(train_val_frame, test_size=0.25, seed=seed)
        except ValueError:
            train_ids, val_ids = train_val_ids, []
    else:
        train_ids, val_ids = train_val_ids, []

    return {
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
    }
