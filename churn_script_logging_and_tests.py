'''
Pytest tests (with logging) for the customer churn library.

Every test runs in a temporary working directory, so the images and models
committed in the repository are never overwritten. Results are logged to
logs/churn_library.log.

Run with:  pytest

Author: Salma Borchani

Date: 5th September 2023
'''

# Import necessary libraries
import os
import logging
from pathlib import Path

import matplotlib
import pytest

matplotlib.use('Agg')

import churn_library as cl  # noqa: E402  pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'bank_data.csv'

CAT_COLUMNS = [
    'Gender',
    'Education_Level',
    'Marital_Status',
    'Income_Category',
    'Card_Category']

# Configure basic logging settings
os.makedirs(ROOT / 'logs', exist_ok=True)
logging.basicConfig(
    filename=ROOT / 'logs' / 'churn_library.log',
    level=logging.INFO,
    filemode='w',
    format='%(asctime)s - %(name)s - %(levelname)s: %(message)s',
    force=True)


@pytest.fixture(name='workdir')
def fixture_workdir(tmp_path, monkeypatch):
    '''
    Run the test inside an empty folder that has the output folders
    churn_library writes to.
    '''
    for folder in ('images/eda', 'images/results', 'models'):
        (tmp_path / folder).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(name='raw_df', scope='module')
def fixture_raw_df():
    '''
    The raw bank data
    '''
    return cl.import_data(DATA_PATH)


@pytest.fixture(name='churn_df')
def fixture_churn_df(raw_df):
    '''
    The raw bank data with the `Churn` target column
    '''
    dataframe = raw_df.copy()
    dataframe['Churn'] = dataframe['Attrition_Flag'].apply(
        lambda val: 0 if val == "Existing Customer" else 1)
    return dataframe


def test_import(raw_df):
    '''
    Test the import_data() function from the churn_library module
    '''
    try:
        assert raw_df.shape[0] > 0
        assert raw_df.shape[1] > 0
        assert 'Attrition_Flag' in raw_df.columns
        logging.info("Testing import_data: SUCCESS")
        logging.info('Rows: %d\tColumns: %d', *raw_df.shape)
    except AssertionError as err:
        logging.error(
            "Testing import_data: The file does not appear to have rows and columns")
        raise err


def test_import_missing_file():
    '''
    import_data() should raise FileNotFoundError for a missing file
    '''
    with pytest.raises(FileNotFoundError):
        cl.import_data(ROOT / 'data' / 'missing.csv')
    logging.info("Testing import_data with a missing file: SUCCESS")


def test_eda(workdir, raw_df):
    '''
    Test the perform_eda() function
    '''
    eda_df = cl.perform_eda(dataframe=raw_df)

    image_files = [
        "churn_distribution.png",
        "customer_age_distribution.png",
        "marital_status_distribution.png",
        "total_trans_ct_distribution.png",
        "heatmap.png"
    ]
    try:
        assert set(eda_df['Churn'].unique()) == {0, 1}
        assert 'Churn' not in raw_df.columns
        for image_file in image_files:
            assert (workdir / 'images' / 'eda' / image_file).is_file()
        logging.info("Testing perform_eda: SUCCESS")
    except AssertionError as err:
        logging.error("Testing perform_eda: missing Churn column or EDA image")
        raise err


def test_encoder_helper(churn_df):
    '''
    Test the encoder_helper() function from the churn_library module
    '''
    try:
        encoded_df = cl.encoder_helper(
            dataframe=churn_df, category_lst=[], response=None)
        # Data should remain the same
        assert encoded_df.equals(churn_df)

        encoded_df = cl.encoder_helper(
            dataframe=churn_df, category_lst=CAT_COLUMNS, response=None)
        # Same columns, categorical values replaced by churn proportions
        assert encoded_df.columns.equals(churn_df.columns)
        assert not encoded_df.equals(churn_df)

        encoded_df = cl.encoder_helper(
            dataframe=churn_df, category_lst=CAT_COLUMNS, response='Churn')
        # One new `<category>_Churn` column per categorical feature
        assert len(encoded_df.columns) == len(churn_df.columns) + len(CAT_COLUMNS)
        for category in CAT_COLUMNS:
            assert encoded_df[category + '_Churn'].between(0, 1).all()
        logging.info("Testing encoder_helper: SUCCESS")
    except AssertionError as err:
        logging.error("Testing encoder_helper: ERROR")
        raise err


def test_perform_feature_engineering(churn_df):
    '''
    Test perform_feature_engineering()
    '''
    x_train, x_test, y_train, y_test = cl.perform_feature_engineering(
        churn_df, response='Churn')
    try:
        assert x_train.shape[1] == x_test.shape[1] == 19
        assert len(x_train) == len(y_train)
        assert len(x_test) == len(y_test)
        assert len(x_train) + len(x_test) == len(churn_df)
        assert len(x_test) == pytest.approx(0.3 * len(churn_df), abs=1)
        logging.info(
            "Testing perform_feature_engineering: SUCCESS, shapes %s %s",
            x_train.shape,
            x_test.shape)
    except AssertionError as err:
        logging.error(
            "Testing perform_feature_engineering: unexpected train/test shapes")
        raise err


def test_train_models(workdir, churn_df):
    '''
    Test train_models() function from the churn_library module.
    A small grid keeps the test fast; the default grid is used in production.
    '''
    x_train, x_test, y_train, y_test = cl.perform_feature_engineering(
        churn_df, response='Churn')
    cl.train_models(x_train, x_test, y_train, y_test,
                    param_grid={'n_estimators': [20], 'max_depth': [5]})

    expected_files = [
        'models/logistic_model.pkl',
        'models/rfc_model.pkl',
        'images/results/roc_curve_result.png',
        'images/results/rf_results.png',
        'images/results/logistic_results.png',
        'images/results/feature_importances.png',
    ]
    try:
        for file_name in expected_files:
            assert (workdir / file_name).is_file(), file_name
        logging.info("Testing train_models: SUCCESS")
    except AssertionError as err:
        logging.error("Testing train_models: No such file on disk: %s", err)
        raise err
