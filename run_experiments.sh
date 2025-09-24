#!/bin/bash

# This script automates running the fleet classification pipeline with a grid
# of specified parameters to test different combinations.
#
# It includes error checking to immediately stop if the Python script fails.
#
# Usage:
# 1. Make this script executable: chmod +x run_experiments_fixed.sh
# 2. Run the script from the project's root directory: ./run_experiments_fixed.sh

# --- Strict Error Checking ---
# Exit immediately if a command exits with a non-zero status.
set -e
# The return value of a pipeline is the value of the last command to exit with a non-zero status.
set -o pipefail


echo "Starting all model experiments..."

# --- Define the parameter combinations to test ---
CSV_FILES=(
    "stage/final_merged_data_10.csv.gz"
)
N_ITERS=(50)
MODELS=("xgboost" "lightgbm" "randomforest") # options "xgboost" "lightgbm" "randomforest"
NAICS_BIN_STRATEGIES=("target_driven")
# Using a fixed bin strategy for this experiment run
BIN_STRATEGY="explicit3"

# --- NEW: Define the imbalance and class weight strategies to loop through ---
IMBALANCE_STRATEGIES=("none") #"none" "SMOTE"
CLASS_WEIGHT_STRATEGIES=("simple_manual")


# Activate the project's virtual environment if it exists
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# --- Loop through every combination of parameters ---
for csv_file in "${CSV_FILES[@]}"
do
    for n_iter_value in "${N_ITERS[@]}"
    do
        for model in "${MODELS[@]}"
        do
            for naics_strategy in "${NAICS_BIN_STRATEGIES[@]}"
            do
                # --- NEW: Loop through imbalance strategies ---
                for imbalance_strat in "${IMBALANCE_STRATEGIES[@]}"
                do
                    # --- NEW: Loop through class weight strategies ---
                    for class_weight_strat in "${CLASS_WEIGHT_STRATEGIES[@]}"
                    do
                        # --- REMOVED THE FAILING LOGIC ---
                        # The previous conditional logic to skip runs was flawed and is removed.
                        # The Python script's logic will handle this combination correctly.

                        BAR="=================================================================="
                        printf "\n%s\n" "$BAR"
                        printf "RUNNING:\n"
                        printf "  %-22s %s\n" "- CSV File:" "${csv_file}"
                        printf "  %-22s %s\n" "- Model:" "${model}"
                        printf "  %-22s %s\n" "- N_iter:" "${n_iter_value}"
                        # --- NEW: Updated print statements ---
                        printf "  %-22s %s\n" "- Imbalance Strategy:" "${imbalance_strat}"
                        printf "  %-22s %s\n" "- Class Weight Strategy:" "${class_weight_strat}"
                        # --- NEW: Updated note based on the combination ---
                        NOTE_STRATEGY="${imbalance_strat}_${class_weight_strat}"
                        printf "  %-22s %s\n" "- Note:" "Combination: ${NOTE_STRATEGY}. Add Sales Per Employee, Employee Concentration Ratio and State and Legal Status Interaction."
                        printf "%s\n" "$BAR"
                        
                        # --- ADDED: Print the Python command to the console ---
                        printf "Executing command: python leadvector/fleet_classification.py --model '%s' --bin_strategy '%s' --csv_path '%s' --n_iter '%s' --imbalance_strategy '%s' --class_weight_strategy '%s' --note 'Automated Run: %s'\n" \
                            "$model" "$BIN_STRATEGY" "$csv_file" "$n_iter_value" "$imbalance_strat" "$class_weight_strat" "${NOTE_STRATEGY}"

                        # Execute the python script with the current combination of arguments
                        python leadvector/fleet_classification.py \
                            --model "$model" \
                            --bin_strategy "$BIN_STRATEGY" \
                            --csv_path "$csv_file" \
                            --n_iter "$n_iter_value" \
                            --imbalance_strategy "$imbalance_strat" \
                            --class_weight_strategy "$class_weight_strat" \
                            --note "Automated Run: ${NOTE_STRATEGY} 1.0:1.1:3.5. Add Sales Per Employee, Employee Concentration Ratio and State and Legal Status Interaction." 2>&1
                        
                        echo "COMPLETED: ${model} on ${csv_file} with n_iter ${n_iter_value} and strategies ${imbalance_strat}/${class_weight_strat}"
                        echo "" # Add a blank line for readability
                    done
                done
            done
        done
    done
done

# Deactivate the virtual environment if it was activated
if [ -d ".venv" ]; then
    echo "Deactivating virtual environment."
    deactivate
fi

echo "All experiments have been completed."