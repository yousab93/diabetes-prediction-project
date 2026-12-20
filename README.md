# Diabetes Prediction Using Machine Learning

Project 7 compares four classifiers that predict the `diabetes` label from tabular health indicators such as age, BMI, blood pressure, and laboratory measurements. The project includes a Jupyter notebook for the diabetes experiment and a Streamlit app for exploring datasets and training models interactively.

## Install dependencies

The project was run with Python 3.13. Open a terminal in the project folder and run the commands for your operating system.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install streamlit pandas numpy plotly joblib scikit-learn matplotlib seaborn jupyterlab openpyxl xlrd
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install streamlit pandas numpy plotly joblib scikit-learn matplotlib seaborn jupyterlab openpyxl xlrd
```

`openpyxl` and `xlrd` enable reading `.xlsx` and `.xls` files, respectively. The supplied project dataset is a CSV.

## Run the Streamlit app

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m streamlit run appp.py
```

```bash
# macOS or Linux
.venv/bin/python -m streamlit run appp.py
```

1. Open the local address printed in the terminal.
2. In the sidebar, upload `Diabetes_Dataset_30_Columns.csv`.
3. Use **Dashboard & Explorer**, **Data Cleaning**, and **EDA & Visualization** to inspect the data.
4. In **Machine Learning & Ensemble**, select `diabetes` as the target and **Classification** as the problem type, then click **Train & Compare Models**. After training, use the prediction form or open **Export** to download the results.

The app trains models on the uploaded data using its own settings. The notebook records the four-model experiment for Project 7.

## Run the notebook

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m jupyterlab
```

```bash
# macOS or Linux
.venv/bin/python -m jupyterlab
```

Open `lastp.ipynb` in JupyterLab, select the Python kernel from the environment above, and run all cells. Keep the notebook and `Diabetes_Dataset_30_Columns.csv` in the same folder. The notebook trains K-Nearest Neighbors, Decision Tree, Random Forest, and Logistic Regression, then compares them and saves the results.

## Project files

| File | Contents |
| --- | --- |
| `appp.py` | Streamlit app |
| `lastp.ipynb` | Data cleaning, exploratory analysis, preprocessing, training, and evaluation |
| `Diabetes_Dataset_30_Columns.csv` | Original dataset used in the notebook |
| `Diabetes_Cleaned_Descriptive.csv` and `Diabetes_Encoded_Descriptive.csv` | Data exports for descriptive analysis |
| `Diabetes_Model_Results.csv` | Model comparison and evaluation metrics |
| `diabetes_success_model.joblib` | Selected model and its preprocessing pipeline |
| `diabetes_*.png` | Saved charts and confusion matrices |
| `General Project Requirements.pdf` | Assignment requirements |
