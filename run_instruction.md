### How to Run the Flexible Classification Pipeline

The script now supports three different models: XGBoost, LightGBM, and RandomForest.

**Prerequisites:**

1. Open your terminal.
2. Navigate to your project's **root directory** (`aips-northstar`).
3. Activate your virtual environment (e.g., `source .venv/bin/activate`).
4. Ensure you have the required models installed (`pip install xgboost lightgbm scikit-learn`).

**Example 1: Run RandomForest with the `log3` binning strategy**
```bash
python leadvector/fleet_classification.py --model randomforest --bin_strategy log3
python leadvector/fleet_classification.py --model xgboost --bin_strategy explicit3
python leadvector/fleet_classification.py --model lightgbm --bin_strategy log3
```

**Development Mode (With Plots)**
Add the --plot flag at the end of the command to generate and display all visualizations (ROC, Feature Importance, SHAP).
```bash
python leadvector/fleet_classification.py --model randomforest --bin_strategy explicit3 --plot
```
**Extract data**
# First, make sure you are in the correct starting directory
cd ~/aips-northstar

# Now, run the module using its full path
python -m leadvector.data_processing.extraction --card-count 10

python -m leadvector.data_processing.extraction --card-count 10 > pipeline_log_10.txt 2>&1
nohup python -m leadvector.data_processing.extraction --card-count 10 > tmp/pipeline_log_10.txt 2>&1 &
nohup ./run_experiments.sh > tmp/run_experiments_$(date +\%Y\%m\%d_\%H\%M\%S).log 2>&1 &