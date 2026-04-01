import datetime
import io
import json
import requests
import zipfile
import warnings
import pandas as pd
import numpy as np
from sklearn import ensemble, model_selection

# Imports
from evidently import Report, Dataset, DataDefinition, Regression
from evidently.presets import DataDriftPreset, RegressionPreset
from evidently.legacy.metric_preset import TargetDriftPreset
from evidently.ui.workspace import Workspace
from evidently.sdk.panels import line_plot_panel, PanelMetric

# Suppress warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

# Constants
TARGET = 'cnt'
PRED_COL = 'prediction' 
NUMVARS = ['temp', 'atemp', 'hum', 'windspeed', 'mnth', 'hr', 'weekday']
CATVARS = ['season', 'holiday', 'workingday']
FEATURES = NUMVARS + CATVARS
WORKSPACE_NAME = "bike_share_workspace"
PROJECT_NAME = "Bike Sharing Monitoring"

def fetch_data() -> pd.DataFrame:
    url = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    content = requests.get(url, verify=False).content
    with zipfile.ZipFile(io.BytesIO(content)) as arc:
        raw_data = pd.read_csv(arc.open("hour.csv"), header=0, sep=',', parse_dates=['dteday'])
    return raw_data

def process_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    raw_data.index = raw_data.apply(
        lambda row: datetime.datetime.combine(row.dteday.date(), datetime.time(row.hr)), 
        axis=1
    )
    return raw_data

def run_monitoring_pipeline():
    print("Ingesting data...")
    raw_data = process_data(fetch_data())
    
    reference_jan = raw_data.loc['2011-01-01 00:00:00':'2011-01-28 23:00:00']
    
    # Step 1 & 2: Train/Test split for Validation
    X_val_train, X_val_test, y_val_train, y_val_test = model_selection.train_test_split(
        reference_jan[FEATURES], reference_jan[TARGET], test_size=0.3, random_state=42
    )
    val_regressor = ensemble.RandomForestRegressor(random_state=0, n_estimators=50)
    val_regressor.fit(X_val_train, y_val_train)
    
    # Prepare Validation Data
    val_train_df = X_val_train.copy()
    val_train_df[TARGET] = y_val_train
    val_train_df[PRED_COL] = val_regressor.predict(X_val_train)
    
    val_test_df = X_val_test.copy()
    val_test_df[TARGET] = y_val_test
    val_test_df[PRED_COL] = val_regressor.predict(X_val_test)

    # Step 3: Model Training on full January data (Production Model)
    print("Training production model...")
    X_train, y_train = reference_jan[FEATURES], reference_jan[TARGET]
    regressor = ensemble.RandomForestRegressor(random_state=0, n_estimators=50)
    regressor.fit(X_train, y_train)
    
    # Prepare Production Reference
    prod_ref = reference_jan[FEATURES + [TARGET]].copy()
    prod_ref[PRED_COL] = regressor.predict(prod_ref[FEATURES])
    
    # Workspace Setup
    workspace = Workspace.create(WORKSPACE_NAME)
    
    # Check if project exists, else create it
    projects = workspace.list_projects()
    project = next((p for p in projects if p.name == PROJECT_NAME), None)
    
    if project is None:
        project = workspace.create_project(PROJECT_NAME)
        project.description = "UCI Bike Sharing Monitoring - Modern API"
        
        # Configuration du Dashboard
        project.dashboard.add_panel(
            line_plot_panel(
                title="Model Performance (MAE) over Time",
                values=[PanelMetric(metric="MAE", legend="MAE")],
                size='full'
            )
        )
        project.save()

    # Definition des colonnes
    data_def = DataDefinition(
        regression=[Regression(target=TARGET, prediction=PRED_COL)],
        numerical_columns=NUMVARS + [TARGET],
        categorical_columns=CATVARS
    )

    # Wrap data in Dataset objects
    prod_dataset = Dataset.from_pandas(prod_ref, data_definition=data_def)
    
    # Wrap validation data
    val_train_dataset = Dataset.from_pandas(val_train_df, data_definition=data_def)
    val_test_dataset = Dataset.from_pandas(val_test_df, data_definition=data_def)

    # Step 2: Validation (using train/test split)
    print("Generating Validation Report...")
    val_report = Report(metrics=[RegressionPreset()])
    val_snapshot = val_report.run(reference_data=val_train_dataset, current_data=val_test_dataset)
    workspace.add_run(project.id, val_snapshot)
    
    # Production Model Report (Jan)
    print("Generating Production Model Report (Jan)...")
    prod_report = Report(metrics=[RegressionPreset()])
    prod_snapshot = prod_report.run(reference_data=None, current_data=prod_dataset)
    workspace.add_run(project.id, prod_snapshot)
    
    # Step 4: Weekly Monitoring
    weeks = {
        "Week 1": ('2011-01-29 00:00:00', '2011-02-07 23:00:00'),
        "Week 2": ('2011-02-07 00:00:00', '2011-02-14 23:00:00'),
        "Week 3": ('2011-02-15 00:00:00', '2011-02-21 23:00:00')
    }
    
    weekly_maes = {}
    
    for week_name, (start, end) in weeks.items():
        print(f"Monitoring {week_name}...")
        curr_df = raw_data.loc[start:end][FEATURES + [TARGET]].copy()
        curr_df[PRED_COL] = regressor.predict(curr_df[FEATURES])
        curr_dataset = Dataset.from_pandas(curr_df, data_definition=data_def)
        
        report = Report(metrics=[RegressionPreset()])
        snapshot = report.run(reference_data=prod_dataset, current_data=curr_dataset)
        workspace.add_run(project.id, snapshot)
        
        # Extraction des metriques pour analyse
        m = snapshot.dict()
        mae = next(met['value']['mean'] for met in m['metrics'] if 'MAE' in met['metric_name'])
        weekly_maes[week_name] = mae
        print(f"{week_name} MAE: {mae:.2f}")

    # Step 5: Target Drift for Worst Week
    worst_week = max(weekly_maes, key=weekly_maes.get)
    print(f"Worst week: {worst_week}")
    
    start_w, end_w = weeks[worst_week]
    worst_df = raw_data.loc[start_w:end_w][FEATURES + [TARGET]].copy()
    worst_df[PRED_COL] = regressor.predict(worst_df[FEATURES])
    worst_dataset = Dataset.from_pandas(worst_df, data_definition=data_def)
    
    target_drift_report = Report(metrics=[DataDriftPreset(columns=[TARGET])])
    target_snapshot = target_drift_report.run(reference_data=prod_dataset, current_data=worst_dataset)
    workspace.add_run(project.id, target_snapshot)
    
    # Step 6: Data Drift for Last Week (Numerical)
    print("Generating Data Drift Report...")
    # Derive des donnees numeriques uniquement
    num_data_def = DataDefinition(numerical_columns=NUMVARS)
    last_week_df = raw_data.loc['2011-02-15':'2011-02-21'][NUMVARS]
    last_week_dataset = Dataset.from_pandas(last_week_df, data_definition=num_data_def)
    prod_num_dataset = Dataset.from_pandas(prod_ref[NUMVARS], data_definition=num_data_def)

    data_drift_report = Report(metrics=[DataDriftPreset()])
    drift_snapshot = data_drift_report.run(
        reference_data=prod_num_dataset, 
        current_data=last_week_dataset
    )
    workspace.add_run(project.id, drift_snapshot)
    
    print("\nExecution complete. Workspace regenerated.")

if __name__ == "__main__":
    run_monitoring_pipeline()
