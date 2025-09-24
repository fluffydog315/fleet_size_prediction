Markdown

# aips-northstar project structure

This document outlines the directory and file structure for the `aips-northstar` project.

aips-northstar \
├── config\
├── leadvector\
├── notebooks\
├── queries\
├── project_document.md \
├── README.md\
├── requirements.txt\
└── setup_venv.sh

***
## Folder Descriptions

* **`config/`**: This directory holds configuration files. It is the designated place for files like `config.ini` which contain sensitive information such as database credentials, API keys, and other settings that should not be hard-coded into scripts.
* **`leadvector/`**: This is the main source code package for the project. It contains reusable Python modules and scripts, such as data connectors (`snowflake_utils.py`), data processing functions, and modeling code.
* **`notebooks/`**: This folder contains Jupyter notebooks (`.ipynb` files). These are used for interactive data exploration, experimentation, analysis, and visualization.
* **`queries/`**: This directory stores all the `.sql` script files. Keeping SQL queries here in separate files makes the Python code cleaner and allows for easier management and reuse of the queries.

***
## Key File Descriptions

* **`README.md`**: The primary documentation for the project. It typically includes a project overview, setup instructions for new developers, and usage examples.
* **`project_document.md`**: A markdown file for more detailed project documentation, which could include the project plan, findings, or a final report.
* **`requirements.txt`**: This file lists all the Python package dependencies required to run the project. It allows for a consistent and reproducible environment.
* **`setup_venv.sh`**: A shell script to automate the setup of a Python virtual environment (`venv`) and install all the packages listed in `requirements.txt`. Run chmod +X setup_venv.sh before ./setup_venv.sh

***
## Setup kernal 
- First, install the ipykernel package
pip install ipykernel
- Now, register the environment as a new kernel
python -m ipykernel install --user --name=aips-northstar --display-name="Python (aips-northstar)"