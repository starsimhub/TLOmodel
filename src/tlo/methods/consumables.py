"""Checks of the consumables resource files (requests for consumables are handled by the health system)."""
import pandas as pd


def check_format_of_consumables_file(df, fac_ids):
    """Check that we have a complete set of estimates, for every region & facility_type, as defined in the model."""
    months = set(range(1, 13))
    item_codes = set(df.item_code.unique())

    availability_columns = list(filter(lambda x: x.startswith("available_prop"), df.columns))

    assert {"Facility_ID", "month", "item_code"}.issubset(df.columns)
    assert len(availability_columns) > 0

    # Check that all permutations of Facility_ID, month and item_code are present
    pd.testing.assert_index_equal(
        df.set_index(["Facility_ID", "month", "item_code"]).index,
        pd.MultiIndex.from_product([fac_ids, months, item_codes], names=["Facility_ID", "month", "item_code"]),
        check_order=False,
    )

    # Check that every entry for a probability is a float on [0,1]
    assert (df[availability_columns] <= 1.0).all().all() and (df[availability_columns] >= 0.0).all().all()
    assert df[availability_columns].notnull().all().all()
