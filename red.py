import streamlit as st
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
from scipy.signal import butter, filtfilt
import matplotlib.animation as animation

def bandpass_filter(signal, fs, lowcut=0.5, highcut=40, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, signal)
    return y

model = load_model('trained_enhanced_ecg_system_lstm.h5')
st.title("ECG Predictor")

uploaded = st.file_uploader("Upload CSV (time,ecg)", type="csv")
if uploaded:
    df = pd.read_csv(uploaded)
    ecg = df.iloc[:,1].values
    # preprocess same as above...
    ecg_filt = bandpass_filter(ecg, fs=360)
    st.line_chart(ecg_filt[:500])
    # Define window length for prediction
    win_len = 500  # or set to the required length for your model
    # window & predict first window
    w = ecg_filt[:win_len].reshape(1, win_len, 1)
    p = model.predict(w)[0]
    st.write("Prediction probabilities:", p)

# Example simulated ECG data (replace with your real input)
ecg_signal = np.sin(np.linspace(0, 10, 500)) + np.random.normal(0, 0.1, 500)

plt.figure(figsize=(10,4))
plt.plot(ecg_signal, color='blue')
plt.title("ECG Signal")
plt.xlabel("Time (samples)")
plt.ylabel("Amplitude")
plt.savefig("plot1.png")   # change filename for each figure
plt.close()


# Load model
model = load_model("trained_enhanced_ecg_system_lstm.h5")

# Example input shape (adjust to your dataset shape)
sample_input = ecg_signal.reshape(1, 500, 1)

# Get prediction
prediction = model.predict(sample_input)

# Suppose your model outputs probabilities for 2 classes
classes = ["Normal", "Arrhythmia"]

plt.bar(classes, prediction[0])
plt.title("ECG Prediction Probabilities")
plt.ylabel("Probability")
plt.savefig("plot1.png")   # change filename for each figure
plt.close()


fig, ax = plt.subplots()
line, = ax.plot([], [], lw=2)

ax.set_xlim(0, 500)
ax.set_ylim(-2, 2)
ax.set_title("Real-Time ECG")

def init():
    line.set_data([], [])
    return line,

def update(frame):
    x = np.arange(500)
    y = np.sin(np.linspace(0, 10, 500) + frame/10)  # Simulated ECG
    line.set_data(x, y)
    return line,

ani = animation.FuncAnimation(fig, update, frames=100, init_func=init,
                              blit=True, interval=100)
plt.savefig("plot1.png")   # change filename for each figure
plt.close()

