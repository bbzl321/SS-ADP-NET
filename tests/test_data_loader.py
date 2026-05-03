from data.dataset_loader import load_split


def test_sst2_train_nonempty():
    ds = load_split("sst2", "train", max_samples=10)
    assert len(ds) == 10
    row = ds[0]
    assert "text" in row and "label" in row
    assert isinstance(row["text"], str) and len(row["text"]) > 0
    assert row["label"] in (0, 1)


def test_agnews_four_classes():
    ds = load_split("ag_news", "train", max_samples=500)
    labels = set(ds["label"])
    assert labels == {0, 1, 2, 3}


def test_imdb_binary():
    ds = load_split("imdb", "train", max_samples=10)
    for row in ds:
        assert row["label"] in (0, 1)


def test_mnli_sep_in_text():
    ds = load_split("mnli", "validation_matched", max_samples=5)
    assert len(ds) == 5
    for row in ds:
        assert "[SEP]" in row["text"]
        assert row["label"] in (0, 1, 2)
