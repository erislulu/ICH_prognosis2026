import os
import traceback
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sex-specific ICH Prognosis Prediction Model",
    page_icon="ICH",
    layout="wide",
)

APP_TITLE = "Sex-specific ICH Prognosis Prediction Model  性别特异性脑出血预后预测模型"
APP_SUBTITLE_EN = "Switch between male and female models and run prognosis prediction."
APP_SUBTITLE_ZH = "选择性别并开始模型预测"
CLASS_LABELS = {0: "Favorable outcome", 1: "Poor outcome"}

MALE_FEATURES = [
    "Age",
    "NIHSS",
    "GCS",
    "SBP",
    "Hematoma Volume",
    "HB",
    "LYM",
    "NLR",
    "sCr",
    "IVH",
    "SAP",
    "Time to CT",
]
FEMALE_FEATURES = [
    "Age",
    "NIHSS",
    "GCS",
    "Hematoma Volume",
    "Time to CT",
    "NLR",
    "AST",
    "SAP",
]
BINARY_FEATURES = {"IVH", "SAP"}
SEX_LABELS = {"Male": "男性（Male）", "Female": "女性（Female）"}

FEATURE_DESCRIPTIONS = {
    "Age": "年龄，岁 - Age",
    "NIHSS": "NIHSS评分 - NIHSS",
    "GCS": "GCS评分 - GCS",
    "SBP": "入院收缩压，mm/Hg - SBP",
    "Hematoma Volume": "血肿体积，ml - Hematoma Volume",
    "HB": "血红蛋白，g/L - HB",
    "LYM": "淋巴细胞计数,10^9/L - LYM",
    "NLR": "中性粒细胞/淋巴细胞比值 - NLR",
    "sCr": "血肌酐，μmol/L - sCr",
    "IVH": "脑室出血 - IVH",
    "SAP": "卒中相关性肺炎 - SAP",
    "Time to CT": "发病到CT检查时间，h - Time to CT",
    "AST": "谷草转氨酶，U/L - AST",
}

MODEL_CONFIG = {
    "Male": {
        "model_file": "tabpfn_model_male.pkl",
        "features": MALE_FEATURES,
    },
    "Female": {
        "model_file": "tabpfn_model_female.pkl",
        "features": FEMALE_FEATURES,
    },
}

BASE_DIR = Path(__file__).resolve().parent

HARD_CODED_FEATURE_STATS = {
    "Male": {
        "Age": {"min": 18.0, "max": 92.0, "median": 61.0, "step": 1.0},
        "NIHSS": {"min": 0.0, "max": 43.0, "median": 8.0, "step": 0.1},
        "GCS": {"min": 2.0, "max": 15.0, "median": 14.0, "step": 1.0},
        "SBP": {"min": 86.0, "max": 268.0, "median": 170.0, "step": 1.0},
        "Hematoma Volume": {
            "min": 0.06,
            "max": 181.98,
            "median": 11.810500000000001,
            "step": 0.1,
        },
        "HB": {"min": 70.0, "max": 196.0, "median": 144.0, "step": 0.1},
        "LYM": {"min": 0.06941, "max": 8.0837, "median": 1.102365, "step": 0.1},
        "NLR": {
            "min": 0.747645951035782,
            "max": 85.7272727272727,
            "median": 6.747862623310195,
            "step": 0.1,
        },
        "sCr": {"min": 6.5, "max": 1407.0, "median": 74.0, "step": 0.1},
        "IVH": {"min": 0.0, "max": 1.0, "median": 0.0, "step": 1.0},
        "SAP": {"min": 0.0, "max": 1.0, "median": 0.0, "step": 1.0},
        "Time to CT": {
            "min": 0.191388889797963,
            "max": 71.7697222211282,
            "median": 6.36416666640434,
            "step": 0.1,
        },
    },
    "Female": {
        "Age": {"min": 18.0, "max": 93.0, "median": 63.0, "step": 1.0},
        "NIHSS": {"min": 0.0, "max": 40.0, "median": 10.0, "step": 1.0},
        "GCS": {"min": 3.0, "max": 15.0, "median": 14.0, "step": 1.0},
        "Hematoma Volume": {"min": 0.087, "max": 133.48, "median": 10.617, "step": 0.1},
        "Time to CT": {
            "min": 0.283333332510665,
            "max": 71.835000000021,
            "median": 4.94027777784504,
            "step": 0.1,
        },
        "NLR": {"min": 0.536379018612521, "max": 95.3, "median": 6.72727272727273, "step": 0.1},
        "AST": {"min": 10.0, "max": 288.0, "median": 26.0, "step": 1.0},
        "SAP": {"min": 0.0, "max": 1.0, "median": 0.0, "step": 1.0},
    },
}


def _find_model_step_with_model_path(model: Any) -> tuple[str | None, Any]:
    steps = getattr(model, "named_steps", {})
    for step_name, step in steps.items():
        if not hasattr(step, "get_params"):
            continue
        try:
            step_params = step.get_params(deep=False)
        except Exception:
            continue
        if "model_path" in step_params:
            return step_name, step
    return None, None


def _try_set_tabpfn_model_path(model: Any) -> str:
    # 优先用官方更常见的缓存变量名；没有就落到当前目录下
    tabpfn_dir = os.getenv("TABPFN_MODEL_CACHE_DIR") or os.getenv("TABPFN_MODEL_DIR") or str(BASE_DIR / "tabpfn_models")
    os.makedirs(tabpfn_dir, exist_ok=True)

    step_name, _ = _find_model_step_with_model_path(model)
    if step_name is not None:
        try:
            model.set_params(**{f"{step_name}__model_path": tabpfn_dir})
        except Exception:
            pass

    if hasattr(model, "get_params"):
        try:
            top_params = model.get_params(deep=False)
            if "model_path" in top_params:
                model.set_params(model_path=tabpfn_dir)
        except Exception:
            pass

    return tabpfn_dir


@st.cache_resource(show_spinner=False)
def load_model(model_file: str) -> tuple[Any, str, str]:
    model_path = BASE_DIR / model_file
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)
    effective_model_dir = _try_set_tabpfn_model_path(model)
    model_type = type(model).__name__
    return model, effective_model_dir, model_type


def get_feature_stats(model_choice: str, feature: str) -> dict[str, float]:
    return HARD_CODED_FEATURE_STATS[model_choice][feature]


def predict_with_model(model: Any, input_df: pd.DataFrame) -> dict[str, Any]:
    pred_array = model.predict(input_df)
    pred = pred_array[0] if hasattr(pred_array, "__len__") else pred_array

    classes = None
    proba_vector = None
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(input_df))
        if proba.ndim == 2 and proba.shape[0] == 1:
            proba_vector = proba[0].astype(float)
            classes = getattr(model, "classes_", np.arange(proba_vector.shape[0]))

    result = {
        "prediction": pred,
        "classes": classes,
        "proba_vector": proba_vector,
        "prob_class_0": None,
        "prob_class_1": None,
    }

    if proba_vector is not None and classes is not None:
        class_list = list(classes)
        if 0 in class_list:
            result["prob_class_0"] = float(proba_vector[class_list.index(0)])
        if 1 in class_list:
            result["prob_class_1"] = float(proba_vector[class_list.index(1)])
        if result["prob_class_0"] is None and result["prob_class_1"] is None and len(proba_vector) == 2:
            result["prob_class_0"] = float(proba_vector[0])
            result["prob_class_1"] = float(proba_vector[1])

    return result



def format_class_label(value: Any) -> str:
    try:
        ivalue = int(value)
    except Exception:
        return str(value)
    return CLASS_LABELS.get(ivalue, f"Class {ivalue}")



def render_sidebar(model_choice: str, config: dict[str, Any]) -> None:
    st.sidebar.title("Model Settings")
    st.sidebar.markdown(f"**System:** {APP_TITLE}")
    st.sidebar.markdown(f"**Selected model:** {model_choice}")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Variable Definitions")
    for f in config["features"]:
        st.sidebar.markdown(f"- **{f}**: {FEATURE_DESCRIPTIONS.get(f, f)}")



def render_debug_panel(model: Any, model_file: str, model_dir: str, input_df: pd.DataFrame | None = None, result: dict[str, Any] | None = None) -> None:
    with st.expander("Debug info", expanded=False):
        st.write({
            "model_file": model_file,
            "model_type": type(model).__name__,
            "model_dir": model_dir,
            "cwd": os.getcwd(),
            "python": os.sys.version,
            "has_predict": hasattr(model, "predict"),
            "has_predict_proba": hasattr(model, "predict_proba"),
            "classes_": getattr(model, "classes_", None),
        })
        if input_df is not None:
            st.markdown("**Input dataframe**")
            st.dataframe(input_df, use_container_width=True)
        if result is not None:
            st.markdown("**Raw prediction output**")
            st.write(result)



def main() -> None:
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE_EN)
    st.caption(APP_SUBTITLE_ZH)
    st.info("已移除 SHAP 解释图，先确保预测结果稳定输出。")

    model_choice = st.radio(
        "Sex",
        options=["Male", "Female"],
        horizontal=True,
        format_func=lambda x: SEX_LABELS.get(x, x),
    )
    config = MODEL_CONFIG[model_choice]
    features = config["features"]

    # 不再静默失败，直接把完整 traceback 打出来
    try:
        with st.spinner("Loading model..."):
            model, tabpfn_dir, model_type = load_model(config["model_file"])
        st.success(f"Model loaded: {model_type}")
    except Exception as exc:
        st.error(f"Failed to load model: {repr(exc)}")
        st.code(traceback.format_exc())
        st.stop()

    render_sidebar(model_choice, config)
    st.subheader("Input Features")
    st.write("Enter patient features below.")

    stats = {f: get_feature_stats(model_choice, f) for f in features}
    user_inputs: dict[str, float] = {}

    with st.form("prediction_form"):
        cols = st.columns(2)
        for idx, feature in enumerate(features):
            stat = stats[feature]
            with cols[idx % 2]:
                label = f"{feature} ({FEATURE_DESCRIPTIONS.get(feature, feature)})"
                if feature in BINARY_FEATURES:
                    label = f"{label} 无：0 / 有：1"
                    default_value = int(round(float(stat["median"])))
                    user_inputs[feature] = st.selectbox(
                        label=label,
                        options=[0, 1],
                        index=0 if default_value == 0 else 1,
                        key=f"{model_choice}_{feature}",
                    )
                else:
                    user_inputs[feature] = st.number_input(
                        label=label,
                        value=float(stat["median"]),
                        step=float(stat["step"]),
                        format="%.4f",
                        key=f"{model_choice}_{feature}",
                    )

        submitted = st.form_submit_button("Run Prediction", use_container_width=True)

    if not submitted:
        render_debug_panel(model, config["model_file"], tabpfn_dir)
        st.stop()

    input_df = pd.DataFrame([user_inputs], columns=features)
    for c in input_df.columns:
        input_df[c] = pd.to_numeric(input_df[c], errors="coerce")

    if input_df.isnull().any().any():
        st.error("Invalid numeric input detected. Please check all fields.")
        st.dataframe(input_df, use_container_width=True)
        st.stop()

    st.markdown("### Prediction status")
    status = st.empty()
    status.info("Input collected. Starting prediction...")

    try:
        result = predict_with_model(model, input_df)
        status.success("Prediction completed.")
    except Exception as exc:
        status.error("Prediction failed.")
        st.error(f"Prediction failed: {repr(exc)}")
        st.code(traceback.format_exc())
        render_debug_panel(model, config["model_file"], tabpfn_dir, input_df=input_df)
        st.stop()

    st.subheader("Prediction Result")
    st.metric("Predicted Outcome", format_class_label(result["prediction"]))

    if result["prob_class_0"] is not None and result["prob_class_1"] is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Probability of Favorable outcome**")
            st.progress(float(result["prob_class_0"]))
            st.write(f"{result['prob_class_0']:.2%}")
        with c2:
            st.markdown("**Probability of Poor outcome**")
            st.progress(float(result["prob_class_1"]))
            st.write(f"{result['prob_class_1']:.2%}")
    elif result["proba_vector"] is not None and result["classes"] is not None:
        proba_df = pd.DataFrame(
            {
                "Outcome": [format_class_label(c) for c in result["classes"]],
                "Probability": result["proba_vector"],
            }
        )
        st.markdown("**Outcome Probabilities**")
        st.dataframe(proba_df, use_container_width=True)
    else:
        st.warning("Model does not expose `predict_proba`; only class prediction is shown.")

    render_debug_panel(model, config["model_file"], tabpfn_dir, input_df=input_df, result=result)


if __name__ == "__main__":
    main()
