import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

def preprocess_data(df, training=True, encoder=None):

    drop_cols = [
        'trans_date_trans_time',
        'first',
        'last',
        'street',
        'city',
        'state',
        'dob',
        'trans_num'
    ]

    df = df.drop(columns=drop_cols, errors='ignore')

    categorical_cols = [
        'merchant',
        'category',
        'gender',
        'job'
    ]

    if training:

        encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1
        )

        df[categorical_cols] = encoder.fit_transform(
            df[categorical_cols].astype(str)
        )

        return df, encoder

    else:

        df[categorical_cols] = encoder.transform(
            df[categorical_cols].astype(str)
        )

        return df