import pandas as pd

from supportiq.data.generate import generate_tickets
from supportiq.data.preprocess import clean_text, prepare_dataframe, split_data


def test_clean_text_masks_entities():
    out = clean_text("Order #12345 failed! Email me at a.b@x.com or see https://x.com/help, 99 times")
    assert "orderid" in out and "email" in out and "url" in out and "num" in out
    assert "12345" not in out and "@" not in out and "!" not in out


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_generate_is_reproducible_and_balanced():
    a, b = generate_tickets(300, seed=1), generate_tickets(300, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a.category.nunique() == 6


def test_prepare_drops_duplicates_and_empties():
    df = pd.DataFrame({"text": ["Hello!", "Hello!", "", None], "category": ["a", "a", "a", "a"]})
    out = prepare_dataframe(df)
    assert len(out) == 1


def test_split_is_stratified(tickets):
    train, test = split_data(prepare_dataframe(tickets))
    assert abs(len(test) / (len(train) + len(test)) - 0.2) < 0.02
    assert set(train.category) == set(test.category)
