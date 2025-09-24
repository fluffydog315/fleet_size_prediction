#!/bin/bash
# This script creates a virtual environment and installs all project dependencies.

# Define the name of the virtual environment directory
VENV_DIR=".venv"

echo "--- Step 1: Creating virtual environment in '$VENV_DIR' ---"
python3 -m venv $VENV_DIR

# Check if the virtual environment was created successfully
if [ ! -d "$VENV_DIR" ]; then
    echo "ERROR: Could not create the virtual environment."
    exit 1
fi

echo "--- Step 2: Activating the virtual environment ---"
source $VENV_DIR/bin/activate

echo "--- Step 3: Upgrading pip ---"
pip install --upgrade pip

echo "--- Step 4: Installing all dependencies from requirements.txt ---"
# Install all packages listed in the requirements.txt file
pip install -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo "The virtual environment '$VENV_DIR' has been created and all packages are installed."
echo "To activate it in the future, run: source $VENV_DIR/bin/activate"
