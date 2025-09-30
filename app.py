import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Optional: Keras for deep models if present
try:
	from keras.models import load_model
	KERAS_AVAILABLE = True
except Exception:
	KERAS_AVAILABLE = False

# Import analyzer utilities from visualize.py
from visualize import EnhancedMITBIHAnalyzer

st.set_page_config(page_title="ECG Monitoring & Analysis", layout="wide")


# Resolve artifact paths across new folder structure
def _find_first_existing(candidates: list[str]) -> str | None:
    for rel in candidates:
        path = os.path.join(os.getcwd(), rel)
        if os.path.exists(path):
            return path
    return None

ENSEMBLE_MODEL_CANDIDATES = [
    os.path.join("models", "enhanced_mit_bih_model.pkl"),
    "enhanced_mit_bih_model.pkl",
    os.path.join("Datasets", "enhanced_mit_bih_model.pkl"),
]

LSTM_MODEL_CANDIDATES = [
    os.path.join("models", "trained_enhanced_ecg_system_lstm.h5"),
    "trained_enhanced_ecg_system_lstm.h5",
    os.path.join("Datasets", "trained_enhanced_ecg_system_lstm.h5"),
    os.path.join("models", "best_lstm_model.h5"),
    "best_lstm_model.h5",
]

# Cache analyzer loads for performance
@st.cache_resource
def get_cached_analyzer(pkl_path: str | None):
	analyzer = EnhancedMITBIHAnalyzer()
	if pkl_path and os.path.exists(pkl_path):
		analyzer.load_enhanced_models(pkl_path)
	return analyzer


def load_pickled_analyzer(pkl_path: str) -> EnhancedMITBIHAnalyzer:
	analyzer = EnhancedMITBIHAnalyzer()
	analyzer.load_enhanced_models(pkl_path)
	return analyzer


def compute_basic_hr(ecg_signal: np.ndarray, sampling_rate: int = 360) -> float:
	try:
		analyzer = EnhancedMITBIHAnalyzer()
		filtered = analyzer.preprocess_signal(ecg_signal, sampling_rate)
		peaks = analyzer._detect_r_peaks(filtered, sampling_rate)
		if len(peaks) < 2:
			return 0.0
		rr_ms = np.diff(peaks) / sampling_rate * 1000.0
		return float(60000.0 / np.mean(rr_ms)) if np.mean(rr_ms) > 0 else 0.0
	except Exception:
		return 0.0


def section_header(title: str, subtitle: str | None = None):
	st.markdown(f"### {title}")
	if subtitle:
		st.caption(subtitle)


def plot_signal(signal: np.ndarray, title: str = "ECG", samples: int | None = None):
	if samples is not None:
		signal = signal[:samples]
	fig, ax = plt.subplots(figsize=(8, 2.5))
	ax.plot(signal, lw=1.0)
	ax.set_title(title)
	ax.set_xlabel("Samples")
	ax.set_ylabel("Amplitude")
	st.pyplot(fig, clear_figure=True)


def classify_with_analyzer(analyzer: EnhancedMITBIHAnalyzer, ecg_signal: np.ndarray, sampling_rate: int = 360):
	features = analyzer.extract_advanced_features(ecg_signal, sampling_rate)
	# Align features to training order to match scaler/ensemble input shape
	if getattr(analyzer, 'feature_names', None):
		X_ordered = [float(features.get(name, 0.0)) for name in analyzer.feature_names]
		X = np.array([X_ordered]).reshape(1, -1)
	else:
		X = np.array([list(features.values())]).reshape(1, -1)
	X_scaled = analyzer.scaler.transform(X)
	# Try saved ensemble first; on failure, fall back to averaging available base models
	try:
		pred_idx = analyzer.ensemble_model.predict(X_scaled)[0]
		proba = analyzer.ensemble_model.predict_proba(X_scaled)[0]
	except Exception:
		prob_list = []
		for model_attr in ["rf_model", "xgb_model", "lgb_model"]:
			model = getattr(analyzer, model_attr, None)
			if model is None:
				continue
			try:
				p = model.predict_proba(X_scaled)[0]
				prob_list.append(p)
			except Exception:
				continue
		if not prob_list:
			raise ValueError("No compatible classifiers available for prediction. Check installed library versions vs the pickled model.")
		proba = np.mean(np.stack(prob_list, axis=0), axis=0)
		pred_idx = int(np.argmax(proba))
	pred_label = analyzer.label_encoder.inverse_transform([pred_idx])[0]
	return pred_label, proba, list(analyzer.label_encoder.classes_)


def main():
	st.title("Heart Rhythm Monitoring and ECG Analysis")
	st.write("Upload ECG data or use the demo. The app estimates heart rate, analyzes rhythm, and shows predictions.")

	# Sidebar: model selection
	st.sidebar.markdown("## Model & Data")
	ensemble_path = _find_first_existing(ENSEMBLE_MODEL_CANDIDATES)
	lstm_path = _find_first_existing(LSTM_MODEL_CANDIDATES) if KERAS_AVAILABLE else None
	use_pickled = ensemble_path is not None
	use_keras_lstm = KERAS_AVAILABLE and (lstm_path is not None)
	model_choice = st.sidebar.selectbox(
		"Select model backend",
		[opt for opt in [
			f"Ensemble ({os.path.relpath(ensemble_path, os.getcwd())})" if use_pickled else None,
			f"LSTM ({os.path.relpath(lstm_path, os.getcwd())})" if use_keras_lstm else None,
			"Feature-only (no model)"
		] if opt is not None],
		index=0
	)

	fs = st.sidebar.number_input("Sampling rate (Hz)", min_value=100, max_value=1000, value=360, step=10)
	segment_seconds = st.sidebar.slider("Analysis window (s)", min_value=5, max_value=20, value=10)
	segment_len = int(segment_seconds * fs)

	uploaded = st.file_uploader("Upload ECG CSV (time, ecg) or (ecg only)", type=["csv"]) 

	# Prepare analyzer/model
	analyzer: EnhancedMITBIHAnalyzer | None = None
	keras_model = None
	if model_choice.startswith("Ensemble") and use_pickled:
		analyzer = get_cached_analyzer(ensemble_path)
	elif model_choice.startswith("LSTM") and use_keras_lstm:
		keras_model = load_model(lstm_path)

	# Sidebar debug info to diagnose feature count mismatches
	with st.sidebar.expander("Debug info", expanded=False):
		if analyzer is not None:
			st.write("Model:", "Ensemble")
			st.write("Scaler n_features_in_:", getattr(analyzer.scaler, "n_features_in_", None))
			st.write("len(feature_names):", len(getattr(analyzer, "feature_names", []) or []))
			st.write("Ensemble path:", ensemble_path)
		else:
			st.write("Model:", "LSTM" if keras_model is not None else "Feature-only")
			if keras_model is not None:
				st.write("LSTM path:", lstm_path)

	# Data source tabs
	tab_upload, tab_demo = st.tabs(["Upload", "Demo (synthetic)"])

	with tab_upload:
		if uploaded is not None:
			df = pd.read_csv(uploaded)
			if df.shape[1] >= 2:
				ecg = df.iloc[:, 1].astype(float).values
			else:
				ecg = df.iloc[:, 0].astype(float).values
			ecg = ecg[: max(segment_len, len(ecg))]
			plot_signal(ecg, title="Uploaded ECG (first segment)", samples=segment_len)

			hr = compute_basic_hr(ecg, sampling_rate=fs)
			st.metric("Estimated Heart Rate", f"{hr:.1f} bpm")

			if analyzer is not None:
				try:
					pred_label, proba, class_names = classify_with_analyzer(analyzer, ecg[:segment_len], sampling_rate=fs)
					st.subheader("Ensemble Prediction")
					st.write(f"Predicted: {pred_label}")
					proba_df = pd.DataFrame({"Class": class_names, "Probability": proba})
					st.bar_chart(proba_df.set_index("Class"))
				except ValueError as e:
					st.error(f"Prediction failed: {e}")
					st.info("If feature counts differ, clear cache and ensure the loaded .pkl matches the feature set used during training.")
			elif keras_model is not None:
				segment = ecg[:segment_len]
				segment = (segment - np.mean(segment)) / (np.std(segment) + 1e-8)
				segment_reshaped = segment.reshape(1, segment_len, 1)
				pred = keras_model.predict(segment_reshaped, verbose=0)[0]
				st.subheader("LSTM Prediction")
				labels = ["Normal", "Arrhythmia"] if len(pred) == 2 else [f"Class {i}" for i in range(len(pred))]
				proba_df = pd.DataFrame({"Class": labels, "Probability": pred})
				st.bar_chart(proba_df.set_index("Class"))
			else:
				st.info("No model selected or available. Showing heart rate only.")
		else:
			st.info("Upload a CSV file to analyze.")

	with tab_demo:
		st.write("Generates synthetic ECG examples for a quick demo.")
		col1, col2, col3 = st.columns(3)
		if col1.button("Normal sinus rhythm"):
			demo_an = EnhancedMITBIHAnalyzer()
			ecg_demo = demo_an._generate_sample_normal()
			plot_signal(ecg_demo, title="Demo: Normal", samples=segment_len)
			hr = compute_basic_hr(ecg_demo, sampling_rate=fs)
			st.metric("Estimated Heart Rate", f"{hr:.1f} bpm")
		elif col2.button("Atrial fibrillation"):
			demo_an = EnhancedMITBIHAnalyzer()
			ecg_demo = demo_an._generate_sample_afib()
			plot_signal(ecg_demo, title="Demo: AFib", samples=segment_len)
			hr = compute_basic_hr(ecg_demo, sampling_rate=fs)
			st.metric("Estimated Heart Rate", f"{hr:.1f} bpm")
		elif col3.button("PVCs"):
			demo_an = EnhancedMITBIHAnalyzer()
			ecg_demo = demo_an._generate_sample_pvc()
			plot_signal(ecg_demo, title="Demo: PVCs", samples=segment_len)
			hr = compute_basic_hr(ecg_demo, sampling_rate=fs)
			st.metric("Estimated Heart Rate", f"{hr:.1f} bpm")

	st.divider()
	section_header("Notes")
	st.markdown("- This tool is for research/education only. Not for clinical decisions.")
	st.markdown("- Supports `enhanced_mit_bih_model.pkl` ensemble or `trained_enhanced_ecg_system_lstm.h5`.")


if __name__ == "__main__":
	main()


