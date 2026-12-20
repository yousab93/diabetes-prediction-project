import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import io

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, mean_absolute_error,
    mean_squared_error, r2_score
)

st.set_page_config(page_title="Dynamic Data Analysis & ML App", layout="wide")
st.title("Dynamic Data Analysis & Machine Learning Studio")

# ---------------------------------------------------------
# 1. Data Upload (CSV / Excel)
# ---------------------------------------------------------
st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])

if uploaded_file is None:
    st.info("Upload a CSV or Excel file from the sidebar to start the dynamic analysis.")
    st.stop()

# Reset state if a new file is uploaded
file_id = f"{uploaded_file.name}_{uploaded_file.size}"
if st.session_state.get("file_id") != file_id:
    if uploaded_file.name.endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        xls = pd.ExcelFile(uploaded_file)
        sheet = st.sidebar.selectbox("Select Excel Sheet", xls.sheet_names)
        df_raw = pd.read_excel(uploaded_file, sheet_name=sheet)
    st.session_state["file_id"] = file_id
    st.session_state["df"] = df_raw.copy()
    st.session_state["trained_model"] = None

df = st.session_state["df"]

# Dynamic column detection
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

# Navigation
page = st.sidebar.radio(
    "2. Navigate",
    ["Dashboard & Explorer", "Data Cleaning", "EDA & Visualization", "Machine Learning & Ensemble", "Export"]
)

# ---------------------------------------------------------
# Page 1: Dashboard & Data Explorer
# ---------------------------------------------------------
if page == "Dashboard & Explorer":
    st.header("Dashboard & Data Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing Cells", f"{df.isna().sum().sum():,}")
    c4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

    st.subheader("Column Types & Missing Summary")
    summary_df = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Non-Null": df.notna().sum(),
        "Missing Count": df.isna().sum(),
        "Missing %": (df.isna().mean() * 100).round(2),
        "Unique Values": df.nunique()
    })
    st.dataframe(summary_df, use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["First Rows (Head)", "Last Rows (Tail)", "Descriptive Statistics"])
    with tab1:
        st.dataframe(df.head(10), use_container_width=True)
    with tab2:
        st.dataframe(df.tail(10), use_container_width=True)
    with tab3:
        st.dataframe(df.describe(include="all").T, use_container_width=True)

# ---------------------------------------------------------
# Page 2: Data Cleaning
# ---------------------------------------------------------
elif page == "Data Cleaning":
    st.header("Dynamic Data Cleaning")
    st.write("Select cleaning operations to apply directly to the current dataset:")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Remove Duplicate Rows"):
            before = len(df)
            df = df.drop_duplicates().reset_index(drop=True)
            st.session_state["df"] = df
            st.success(f"Removed {before - len(df)} duplicate rows.")

        cols_to_drop = st.multiselect("Drop Columns (e.g., high missingness or IDs)", df.columns.tolist())
        if st.button("Drop Selected Columns") and cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            st.session_state["df"] = df
            st.success(f"Dropped columns: {', '.join(cols_to_drop)}")
            st.rerun()

    with col2:
        st.subheader("Handle Missing Values")
        num_strategy = st.selectbox("Numerical strategy", ["Median", "Mean", "Drop rows"])
        cat_strategy = st.selectbox("Categorical strategy", ["Most Frequent", "Fill 'Unknown'"])
        if st.button("Apply Missing Value Imputation"):
            df_clean = df.copy()
            if num_strategy == "Drop rows":
                df_clean = df_clean.dropna(subset=num_cols).reset_index(drop=True)
            elif num_strategy == "Median":
                for c in num_cols:
                    df_clean[c] = df_clean[c].fillna(df_clean[c].median())
            else:
                for c in num_cols:
                    df_clean[c] = df_clean[c].fillna(df_clean[c].mean())

            for c in cat_cols:
                if df_clean[c].isna().any():
                    if cat_strategy == "Most Frequent":
                        mode_val = df_clean[c].mode()[0] if not df_clean[c].mode().empty else "Unknown"
                        df_clean[c] = df_clean[c].fillna(mode_val)
                    else:
                        df_clean[c] = df_clean[c].fillna("Unknown")

            st.session_state["df"] = df_clean
            st.success("Missing values handled successfully.")
            st.rerun()

    st.subheader("Outlier Handling (IQR Method)")
    if num_cols:
        out_col = st.selectbox("Select numerical column for IQR clipping/inspection", num_cols)
        q1, q3 = df[out_col].quantile(0.25), df[out_col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_count = int(((df[out_col] < lower) | (df[out_col] > upper)).sum())
        st.write(f"Detected **{outlier_count}** outliers in `{out_col}` (bounds: `{lower:.2f}` to `{upper:.2f}`).")
        if st.button(f"Clip outliers in {out_col} (IQR)"):
            df_clean = df.copy()
            df_clean[out_col] = df_clean[out_col].clip(lower, upper)
            st.session_state["df"] = df_clean
            st.success(f"Clipped outliers in `{out_col}`.")
            st.rerun()

# ---------------------------------------------------------
# Page 3: EDA & Visualization
# ---------------------------------------------------------
elif page == "EDA & Visualization":
    st.header("Exploratory Data Analysis & Interactive Charts")
    chart_type = st.selectbox(
        "Choose Chart Type",
        ["Histogram", "Box Plot", "Scatter Plot", "Bar Chart (Count)", "Correlation Heatmap"]
    )

    if chart_type == "Histogram" and num_cols:
        col = st.selectbox("Select Column", num_cols)
        color = st.selectbox("Group by (optional)", ["None"] + cat_cols)
        fig = px.histogram(df, x=col, color=None if color == "None" else color, marginal="box", title=f"Distribution of {col}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Box Plot" and num_cols:
        y_col = st.selectbox("Numerical Column (Y)", num_cols)
        x_col = st.selectbox("Group by (X - optional)", ["None"] + cat_cols + num_cols)
        fig = px.box(df, x=None if x_col == "None" else x_col, y=y_col, title=f"Box Plot of {y_col}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Scatter Plot" and len(num_cols) >= 2:
        x_col = st.selectbox("X Axis", num_cols, index=0)
        y_col = st.selectbox("Y Axis", num_cols, index=1)
        color = st.selectbox("Color by (optional)", ["None"] + df.columns.tolist())
        fig = px.scatter(df, x=x_col, y=y_col, color=None if color == "None" else color, title=f"{y_col} vs {x_col}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Bar Chart (Count)":
        col = st.selectbox("Select Column", cat_cols if cat_cols else df.columns.tolist())
        counts = df[col].value_counts(dropna=False).reset_index()
        counts.columns = [col, "Count"]
        fig = px.bar(counts, x=col, y="Count", title=f"Frequency of {col}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Correlation Heatmap" and len(num_cols) >= 2:
        corr = df[num_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Correlation Heatmap")
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# Page 4: Machine Learning & Ensemble Learning
# ---------------------------------------------------------
elif page == "Machine Learning & Ensemble":
    st.header("Machine Learning & Ensemble Comparison")
    target_col = st.selectbox("Select Target Column", df.columns.tolist(), index=len(df.columns) - 1)
    feature_cols = [c for c in df.columns if c != target_col]

    # Auto-detect problem type
    n_unique = df[target_col].nunique(dropna=True)
    default_task = "Classification" if (df[target_col].dtype == "object" or n_unique <= 15) else "Regression"
    task = st.radio("Problem Type", ["Classification", "Regression"], index=0 if default_task == "Classification" else 1, horizontal=True)

    c1, c2 = st.columns(2)
    test_size = c1.slider("Test Size Ratio", 0.1, 0.4, 0.2, 0.05)
    scaler_choice = c2.selectbox("Scaler", ["StandardScaler", "RobustScaler"])

    if st.button("Train & Compare Models"):
        data_ml = df.dropna(subset=[target_col]).copy()
        X = data_ml[feature_cols]
        y = data_ml[target_col]

        label_encoder = None
        if task == "Classification" and y.dtype == "object":
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(y.astype(str))

        num_features = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

        scaler = StandardScaler() if scaler_choice == "StandardScaler" else RobustScaler()
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]), num_features),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_features)
            ]
        )

        stratify = y if task == "Classification" and pd.Series(y).value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)

        if task == "Classification":
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
                "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
                "Random Forest (Ensemble - Bagging)": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
                "Gradient Boosting (Ensemble - Boosting)": GradientBoostingClassifier(random_state=42)
            }
        else:
            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
                "Random Forest Regressor (Ensemble)": RandomForestRegressor(n_estimators=200, random_state=42),
                "Gradient Boosting Regressor (Ensemble)": GradientBoostingRegressor(random_state=42)
            }

        results = []
        best_score = -np.inf
        best_name = None
        best_pipe = None

        for name, model in models.items():
            pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)

            if task == "Classification":
                avg_mode = "binary" if len(np.unique(y)) == 2 else "weighted"
                acc = accuracy_score(y_test, preds)
                prec = precision_score(y_test, preds, average=avg_mode, zero_division=0)
                rec = recall_score(y_test, preds, average=avg_mode, zero_division=0)
                f1 = f1_score(y_test, preds, average=avg_mode, zero_division=0)
                roc = np.nan
                if len(np.unique(y)) == 2 and hasattr(pipe, "predict_proba"):
                    roc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
                results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC-AUC": roc})
                score = f1
            else:
                mae = mean_absolute_error(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))
                r2 = r2_score(y_test, preds)
                results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
                score = r2

            if score > best_score:
                best_score = score
                best_name = name
                best_pipe = pipe

        res_df = pd.DataFrame(results)
        st.session_state["results_df"] = res_df
        st.session_state["trained_model"] = best_pipe
        st.session_state["best_model_name"] = best_name
        st.session_state["feature_cols"] = feature_cols
        st.session_state["task"] = task
        st.session_state["label_encoder"] = label_encoder

    if st.session_state.get("results_df") is not None:
        st.subheader("Model Comparison Results")
        st.dataframe(st.session_state["results_df"], use_container_width=True)
        st.success(f"Best Model: **{st.session_state['best_model_name']}**")

        # Dynamic single prediction form
        st.subheader("Try Prediction on New Input")
        user_input = {}
        with st.form("predict_form"):
            cols = st.columns(3)
            for idx, col in enumerate(st.session_state["feature_cols"]):
                container = cols[idx % 3]
                if col in num_cols:
                    val = float(df[col].median()) if pd.notna(df[col].median()) else 0.0
                    user_input[col] = container.number_input(col, value=val)
                else:
                    opts = df[col].dropna().unique().tolist()
                    user_input[col] = container.selectbox(col, opts if opts else ["Unknown"])
            submitted = st.form_submit_button("Predict")
            if submitted:
                input_df = pd.DataFrame([user_input])
                pred = st.session_state["trained_model"].predict(input_df)[0]
                if st.session_state["label_encoder"] is not None:
                    pred = st.session_state["label_encoder"].inverse_transform([int(pred)])[0]
                st.info(f"Predicted Output: **{pred}**")

# ---------------------------------------------------------
# Page 5: Export
# ---------------------------------------------------------
elif page == "Export":
    st.header("Export Cleaned Data, Results & Model")

    # CSV Download
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Cleaned Dataset (CSV)", csv_bytes, "cleaned_dataset.csv", "text/csv")

    # Model Evaluation Results Download
    if st.session_state.get("results_df") is not None:
        res_csv = st.session_state["results_df"].to_csv(index=False).encode("utf-8")
        st.download_button("Download Model Comparison (CSV)", res_csv, "model_results.csv", "text/csv")

    # Trained Model Download
    if st.session_state.get("trained_model") is not None:
        buf = io.BytesIO()
        joblib.dump(st.session_state["trained_model"], buf)
        st.download_button("Download Best Trained Model (.pkl)", buf.getvalue(), "best_model.pkl", "application/octet-stream")
