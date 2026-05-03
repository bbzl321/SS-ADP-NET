from datasets import load_dataset, Dataset as HFDataset

_SPLIT_MAP = {
    "sst2": {
        "train":      ("glue", "sst2", "train"),
        "validation": ("glue", "sst2", "validation"),
    },
    "ag_news": {
        "train":      ("ag_news", None, "train"),
        "validation": ("ag_news", None, "test"),
    },
    "imdb": {
        "train":      ("imdb", None, "train"),
        "validation": ("imdb", None, "test"),
    },
    "mnli": {
        "train":                  ("glue", "mnli", "train"),
        "validation_matched":     ("glue", "mnli", "validation_matched"),
        "validation_mismatched":  ("glue", "mnli", "validation_mismatched"),
    },
}

_TEXT_FN = {
    "sst2":    lambda r: r["sentence"],
    "ag_news": lambda r: r["text"],
    "imdb":    lambda r: r["text"],
    "mnli":    lambda r: r["premise"] + " [SEP] " + r["hypothesis"],
}


def load_split(dataset_name: str, split: str,
               max_samples: int = None) -> HFDataset:
    path, name, hf_split = _SPLIT_MAP[dataset_name][split]
    ds = (load_dataset(path, name, split=hf_split)
          if name else load_dataset(path, split=hf_split))
    text_fn = _TEXT_FN[dataset_name]
    ds = ds.map(
        lambda row: {"text": text_fn(row), "label": row["label"]},
        remove_columns=ds.column_names,
    )
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds
