"""
Enhanced ECG Monitoring AI Models Implementation
Combines all previous features with new Model 1 (LSTM/CNN) and Model 2 (RF/SVM)
Maintains MIT-BIH dataset loading, clinical reporting, and comprehensive feature extraction
"""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, cross_val_score, 
                                   StratifiedKFold, GridSearchCV, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                           precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import xgboost as xgb
from lightgbm import LGBMClassifier
from scipy.signal import butter, filtfilt, find_peaks, welch, iirnotch
from scipy.stats import skew, kurtosis, entropy
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
try:
    from tensorflow import keras
    from keras.models import Sequential
    from keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten, Dropout, BatchNormalization
    from keras.optimizers import Adam
    from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

# Additional imports
import joblib
from collections import deque
import time

# Optional advanced imports
try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    print("Warning: PyWavelets not available. Install with: pip install PyWavelets")
    PYWT_AVAILABLE = False

try:
    import wfdb
    print("WFDB library imported successfully")
except ImportError:
    print("Error: WFDB library not found. Please install: pip install wfdb")
    wfdb = None

def get_default_dataset_path():
    """Return the MIT-BIH directory that actually contains record files.
    It tries common locations and searches one level deep to find a folder
    that includes MIT-BIH header files like '100.hea'.
    """
    def contains_mitbih_files(path: str) -> bool:
        try:
            return os.path.isfile(os.path.join(path, '100.hea'))
        except Exception:
            return False

    roots = [
        os.path.join(os.getcwd(), 'dataset'),
        os.path.join(os.getcwd(), 'Datasets'),
        os.path.join(os.getcwd(), 'mit-bih-arrhythmia-database-1.0.0'),
    ]

    # Direct matches
    for root in roots:
        if os.path.isdir(root):
            if contains_mitbih_files(root):
                return root

    # One-level deep search
    for root in roots:
        if os.path.isdir(root):
            try:
                for name in os.listdir(root):
                    candidate = os.path.join(root, name)
                    if os.path.isdir(candidate) and contains_mitbih_files(candidate):
                        return candidate
            except Exception:
                pass

    # Fallback
    return os.path.join(os.getcwd(), 'dataset')

class EnhancedECGAISystem:
    def __init__(self, use_advanced_features=True, use_deep_learning=True):
        # All previous scalers and encoders
        self.scaler = RobustScaler()
        self.deep_scaler = StandardScaler()  # Separate scaler for deep learning
        self.label_encoder = LabelEncoder()
        
        # Previous models (Classical ML)
        self.rf_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.ensemble_model = None
        
        # NEW: Model 1 - Real-time Anomaly Detection
        self.lstm_model = None
        self.cnn_model = None
        self.anomaly_threshold = 0.5
        
        # NEW: Model 2 - SVM for Disease Classification
        self.svm_model = None
        
        # Real-time monitoring
        self.realtime_buffer = deque(maxlen=1000)
        self.feature_buffer = deque(maxlen=100)
        
        # Configuration
        self.use_advanced_features = use_advanced_features
        self.use_deep_learning = use_deep_learning
        
        # Feature metadata
        self.feature_names = None
        self.feature_importance_scores = {}
        
        # All previous clinical mappings
        self.beat_to_condition = {
            'N': 'Normal Sinus Rhythm',
            '.': 'Normal Sinus Rhythm',
            'A': 'Atrial Premature Complex',
            'a': 'Aberrant Atrial Premature Complex',
            'S': 'Supraventricular Premature Complex',
            'J': 'Nodal Premature Complex',
            'V': 'Premature Ventricular Complex',
            'E': 'Ventricular Escape Beat',
            'L': 'Left Bundle Branch Block',
            'R': 'Right Bundle Branch Block',
            'F': 'Fusion Beat',
            '/': 'Paced Beat',
            'f': 'Paced Fusion Beat',
            'Q': 'Unclassifiable Beat',
            '+': 'Rhythm Change',
            '~': 'Signal Quality Change'
        }
        
        # All previous clinical information
        self.condition_info = {
            'Normal Sinus Rhythm': {
                'alert': 'LOW',
                'severity_score': 1,
                'message': 'Normal heart rhythm detected',
                'clinical_significance': 'No immediate concern',
                'precautions': [
                    'Continue regular cardiovascular health maintenance',
                    'Annual cardiac screening recommended'
                ],
                'follow_up': 'Routine annual check-up'
            },
            'Atrial Premature Complex': {
                'alert': 'MEDIUM',
                'severity_score': 3,
                'message': 'Atrial premature beats detected',
                'clinical_significance': 'Usually benign but may indicate underlying conditions',
                'precautions': [
                    'Reduce caffeine and alcohol intake',
                    'Monitor for palpitations'
                ],
                'follow_up': 'Cardiology consultation within 2-4 weeks if symptomatic'
            },
            'Premature Ventricular Complex': {
                'alert': 'HIGH',
                'severity_score': 6,
                'message': 'Premature ventricular contractions detected',
                'clinical_significance': 'May indicate structural heart disease',
                'precautions': [
                    'Immediate cardiology evaluation recommended',
                    'Avoid strenuous activities until medical clearance'
                ],
                'follow_up': 'Urgent cardiology consultation within 24-48 hours'
            },
            'Left Bundle Branch Block': {
                'alert': 'HIGH',
                'severity_score': 7,
                'message': 'Left bundle branch block detected',
                'clinical_significance': 'Often indicates significant cardiac pathology',
                'precautions': [
                    'Urgent cardiology evaluation required',
                    'May indicate coronary artery disease'
                ],
                'follow_up': 'Immediate cardiology consultation'
            },
            'Right Bundle Branch Block': {
                'alert': 'MEDIUM',
                'severity_score': 4,
                'message': 'Right bundle branch block detected',
                'clinical_significance': 'May be benign or indicate right heart pathology',
                'precautions': [
                    'Cardiology consultation recommended',
                    'Baseline echocardiogram recommended'
                ],
                'follow_up': 'Cardiology consultation within 1-2 weeks'
            }
        }
    
    # ========== ALL PREVIOUS FEATURE EXTRACTION METHODS ==========
    
    def extract_advanced_features(self, signal, sampling_rate=360):
        """Extract comprehensive feature set (UNCHANGED from previous code)"""
        features = {}
        
        # Preprocessing
        processed_signal = self.preprocess_signal(signal, sampling_rate)
        
        # Basic time domain features
        features.update(self._extract_time_domain_features(processed_signal))
        
        # Heart rate variability features
        features.update(self._extract_hrv_features(processed_signal, sampling_rate))
        
        # Frequency domain features
        features.update(self._extract_frequency_features(processed_signal, sampling_rate))
        
        if self.use_advanced_features:
            # Wavelet features (only if PyWavelets is available)
            if PYWT_AVAILABLE:
                features.update(self._extract_wavelet_features(processed_signal))
            
            # Morphological features
            features.update(self._extract_morphological_features(processed_signal, sampling_rate))
            
            # Nonlinear features
            features.update(self._extract_nonlinear_features(processed_signal))
            
            # Statistical features
            features.update(self._extract_statistical_features(processed_signal))
        
        return features
    
    def _extract_time_domain_features(self, signal):
        """Extract time domain features (UNCHANGED)"""
        features = {}
        try:
            features['mean'] = np.mean(signal)
            features['std'] = np.std(signal)
            features['variance'] = np.var(signal)
            features['skewness'] = skew(signal)
            features['kurtosis'] = kurtosis(signal)
            features['min'] = np.min(signal)
            features['max'] = np.max(signal)
            features['range'] = features['max'] - features['min']
            features['rms'] = np.sqrt(np.mean(signal**2))
            features['peak_to_peak'] = np.ptp(signal)
            features['mean_abs_deviation'] = np.mean(np.abs(signal - np.mean(signal)))
            features['zero_crossings'] = len(np.where(np.diff(np.sign(signal)))[0])
        except Exception as e:
            # Default values on error
            default_features = {
                'mean': 0, 'std': 0, 'variance': 0, 'skewness': 0, 'kurtosis': 0,
                'min': 0, 'max': 0, 'range': 0, 'rms': 0, 'peak_to_peak': 0,
                'mean_abs_deviation': 0, 'zero_crossings': 0
            }
            features.update(default_features)
        
        return features
    
    def _extract_hrv_features(self, signal, sampling_rate):
        """Extract heart rate variability features (UNCHANGED)"""
        features = {}
        
        try:
            # Enhanced R-peak detection
            peaks = self._detect_r_peaks(signal, sampling_rate)
            
            if len(peaks) > 2:
                # RR intervals in milliseconds
                rr_intervals = np.diff(peaks) / sampling_rate * 1000
                
                # Time domain HRV
                features['heart_rate'] = 60000 / np.mean(rr_intervals)
                features['mean_rr'] = np.mean(rr_intervals)
                features['std_rr'] = np.std(rr_intervals)
                features['rmssd'] = np.sqrt(np.mean(np.diff(rr_intervals)**2))
                features['pnn50'] = np.sum(np.abs(np.diff(rr_intervals)) > 50) / len(rr_intervals) * 100
                features['pnn20'] = np.sum(np.abs(np.diff(rr_intervals)) > 20) / len(rr_intervals) * 100
                features['cv_rr'] = np.std(rr_intervals) / np.mean(rr_intervals) * 100
                
                # QRS features
                features['qrs_count'] = len(peaks)
                features['avg_qrs_amplitude'] = np.mean([signal[peak] for peak in peaks])
                features['std_qrs_amplitude'] = np.std([signal[peak] for peak in peaks])
                
            else:
                # Default values
                default_hrv = {
                    'heart_rate': 0, 'mean_rr': 0, 'std_rr': 0, 'rmssd': 0,
                    'pnn50': 0, 'pnn20': 0, 'cv_rr': 0,
                    'qrs_count': 0, 'avg_qrs_amplitude': 0, 'std_qrs_amplitude': 0
                }
                features.update(default_hrv)
                
        except Exception as e:
            # Fallback values
            default_hrv = {
                'heart_rate': 0, 'mean_rr': 0, 'std_rr': 0, 'rmssd': 0,
                'pnn50': 0, 'pnn20': 0, 'cv_rr': 0,
                'qrs_count': 0, 'avg_qrs_amplitude': 0, 'std_qrs_amplitude': 0
            }
            features.update(default_hrv)
        
        return features
    
    def _extract_frequency_features(self, signal, sampling_rate):
        """Extract frequency domain features (UNCHANGED)"""
        features = {}
        
        try:
            # Power spectral density using Welch method
            freqs, psd = welch(signal, sampling_rate, nperseg=min(256, len(signal)//4))
            
            # Frequency bands (Hz)
            vlf_band = (0.0033, 0.04)   # Very low frequency  
            lf_band = (0.04, 0.15)      # Low frequency
            hf_band = (0.15, 0.4)       # High frequency
            
            # Power in each band
            features['vlf_power'] = np.trapz(psd[(freqs >= vlf_band[0]) & (freqs < vlf_band[1])])
            features['lf_power'] = np.trapz(psd[(freqs >= lf_band[0]) & (freqs < lf_band[1])])
            features['hf_power'] = np.trapz(psd[(freqs >= hf_band[0]) & (freqs < hf_band[1])])
            
            # Ratios
            total_power = features['vlf_power'] + features['lf_power'] + features['hf_power']
            if total_power > 0:
                features['lf_hf_ratio'] = features['lf_power'] / features['hf_power'] if features['hf_power'] > 0 else 0
            else:
                features['lf_hf_ratio'] = 0
            
            # Spectral features
            features['dominant_frequency'] = freqs[np.argmax(psd)]
            features['spectral_centroid'] = np.sum(freqs * psd) / np.sum(psd)
            features['spectral_entropy'] = entropy(psd + 1e-12)
            
        except Exception as e:
            # Default frequency features
            default_freq = {
                'vlf_power': 0, 'lf_power': 0, 'hf_power': 0,
                'lf_hf_ratio': 0, 'dominant_frequency': 0,
                'spectral_centroid': 0, 'spectral_entropy': 0
            }
            features.update(default_freq)
        
        return features
    
    def _extract_wavelet_features(self, signal):
        """Extract wavelet transform features (UNCHANGED)"""
        features = {}
        
        try:
            # Discrete wavelet transform
            wavelet = 'db4'  # Daubechies 4
            coeffs = pywt.wavedec(signal, wavelet, level=5)
            
            # Features from each decomposition level
            for i, coeff in enumerate(coeffs):
                features[f'wavelet_energy_level_{i}'] = np.sum(coeff**2)
                features[f'wavelet_std_level_{i}'] = np.std(coeff)
                features[f'wavelet_mean_level_{i}'] = np.mean(np.abs(coeff))
            
            # Relative wavelet energy
            total_energy = sum(np.sum(c**2) for c in coeffs)
            if total_energy > 0:
                for i, coeff in enumerate(coeffs):
                    features[f'relative_wavelet_energy_level_{i}'] = np.sum(coeff**2) / total_energy
            
        except Exception as e:
            # Default wavelet features
            for i in range(6):  # 5 levels + approximation
                features[f'wavelet_energy_level_{i}'] = 0
                features[f'wavelet_std_level_{i}'] = 0
                features[f'wavelet_mean_level_{i}'] = 0
                features[f'relative_wavelet_energy_level_{i}'] = 0
        
        return features
    
    def _extract_morphological_features(self, signal, sampling_rate):
        """Extract morphological features (UNCHANGED)"""
        features = {}
        
        try:
            peaks = self._detect_r_peaks(signal, sampling_rate)
            
            if len(peaks) > 0:
                # Beat analysis
                beat_segments = []
                beat_length = int(0.8 * sampling_rate)  # 800ms beats
                
                for peak in peaks:
                    start = max(0, peak - beat_length//3)
                    end = min(len(signal), peak + 2*beat_length//3)
                    if end - start > beat_length//2:
                        beat_segments.append(signal[start:end])
                
                if beat_segments:
                    # Average beat morphology
                    min_length = min(len(beat) for beat in beat_segments)
                    normalized_beats = [beat[:min_length] for beat in beat_segments]
                    avg_beat = np.mean(normalized_beats, axis=0)
                    
                    features['beat_morphology_std'] = np.std(avg_beat)
                    features['beat_morphology_skew'] = skew(avg_beat)
                    features['beat_morphology_kurtosis'] = kurtosis(avg_beat)
                    
                    # QRS width estimation
                    r_peak_idx = len(avg_beat) // 3
                    features['estimated_qrs_width'] = 100  # Default value
                
            else:
                features.update({
                    'beat_morphology_std': 0, 'beat_morphology_skew': 0, 
                    'beat_morphology_kurtosis': 0, 'estimated_qrs_width': 0
                })
                
        except Exception as e:
            features.update({
                'beat_morphology_std': 0, 'beat_morphology_skew': 0, 
                'beat_morphology_kurtosis': 0, 'estimated_qrs_width': 0
            })
        
        return features
    
    def _extract_nonlinear_features(self, signal):
        """Extract nonlinear dynamics features (UNCHANGED)"""
        features = {}
        
        try:
            # Simplified nonlinear features
            features['approximate_entropy'] = self._calculate_approximate_entropy(signal)
            features['sample_entropy'] = 0  # Simplified for now
            features['dfa_alpha1'] = 1.0  # Default value
            
        except Exception as e:
            features.update({
                'approximate_entropy': 0, 'sample_entropy': 0, 'dfa_alpha1': 0
            })
        
        return features
    
    def _extract_statistical_features(self, signal):
        """Extract additional statistical features (UNCHANGED)"""
        features = {}
        
        try:
            # Higher order moments
            features['moment_3'] = np.mean((signal - np.mean(signal))**3)
            features['moment_4'] = np.mean((signal - np.mean(signal))**4)
            
            # Percentiles
            features['percentile_25'] = np.percentile(signal, 25)
            features['percentile_75'] = np.percentile(signal, 75)
            features['iqr'] = features['percentile_75'] - features['percentile_25']
            
            # Signal energy and power
            features['signal_energy'] = np.sum(signal**2)
            features['average_power'] = np.mean(signal**2)
            
            # Hjorth parameters
            diff_signal = np.diff(signal)
            features['hjorth_activity'] = np.var(signal)
            features['hjorth_mobility'] = np.sqrt(np.var(diff_signal) / np.var(signal)) if np.var(signal) > 0 else 0
            
        except Exception as e:
            features.update({
                'moment_3': 0, 'moment_4': 0, 'percentile_25': 0, 'percentile_75': 0,
                'iqr': 0, 'signal_energy': 0, 'average_power': 0,
                'hjorth_activity': 0, 'hjorth_mobility': 0
            })
        
        return features
    
    def _detect_r_peaks(self, signal, sampling_rate):
        """Enhanced R-peak detection (UNCHANGED)"""
        try:
            # Simple peak detection with adaptive threshold
            threshold = 0.3 * np.max(np.abs(signal))
            min_distance = int(0.4 * sampling_rate)  # Minimum 400ms between beats
            
            peaks, _ = find_peaks(signal, height=threshold, distance=min_distance)
            
            return peaks if len(peaks) > 0 else np.array([])
                
        except Exception as e:
            return np.array([])
    
    def _calculate_approximate_entropy(self, signal, m=2, r=0.2):
        """Calculate approximate entropy (UNCHANGED)"""
        try:
            # Simplified implementation
            N = len(signal)
            if N < 10:
                return 0
                
            # Basic entropy calculation
            hist, _ = np.histogram(signal, bins=10)
            hist = hist + 1e-12  # Avoid log(0)
            hist = hist / np.sum(hist)
            return -np.sum(hist * np.log(hist))
        except:
            return 0
    
    def preprocess_signal(self, signal, sampling_rate=360):
        """Enhanced signal preprocessing (UNCHANGED)"""
        try:
            # Remove baseline wander (high-pass filter)
            nyquist = sampling_rate / 2
            low_cutoff = 0.5 / nyquist
            high_cutoff = min(40 / nyquist, 0.99)  # Ensure cutoff < 1
            
            if low_cutoff < high_cutoff:
                b, a = butter(4, [low_cutoff, high_cutoff], btype='band')
                filtered_signal = filtfilt(b, a, signal)
            else:
                filtered_signal = signal
            
            # Notch filter for powerline interference
            for freq in [50, 60]:
                if freq < sampling_rate / 2:
                    try:
                        b_notch, a_notch = iirnotch(freq, 30, sampling_rate)
                        filtered_signal = filtfilt(b_notch, a_notch, filtered_signal)
                    except:
                        pass  # Skip if filter design fails
            
            return filtered_signal
            
        except Exception as e:
            # Return original signal if filtering fails
            return signal
    
    # ========== PREVIOUS DATASET LOADING METHODS ==========
    
    def load_mit_bih_dataset(self, dataset_path, max_records=None, segment_length=10, 
                           overlap_ratio=0.5, balance_classes=False):
        """Enhanced dataset loading (UNCHANGED from previous code)"""
        print(f"Loading MIT-BIH dataset from: {dataset_path}")
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
        
        if wfdb is None:
            raise ImportError("WFDB library not available. Please install: pip install wfdb")
        
        # Find available records
        available_records = []
        test_records = ['100', '101', '102', '103', '104', '105']  # Start with common records
        
        for record in test_records:
            hea_file = os.path.join(dataset_path, f"{record}.hea")
            if os.path.exists(hea_file):
                available_records.append(record)
        
        print(f"Found {len(available_records)} records in the dataset")
        
        if max_records:
            available_records = available_records[:max_records]
        
        all_features = []
        all_labels = []
        all_raw_segments = []  # NEW: Store raw segments for deep learning
        record_info = []
        
        sampling_rate = 360
        segment_samples = segment_length * sampling_rate
        overlap_samples = int(segment_samples * overlap_ratio)
        
        for i, record in enumerate(available_records):
            try:
                print(f"Processing record {record} ({i+1}/{len(available_records)})...")
                
                # Load ECG signal data
                record_path = os.path.join(dataset_path, record)
                signals, fields = wfdb.rdsamp(record_path)
                
                # Load annotations
                annotation = wfdb.rdann(record_path, 'atr')
                
                # Use first lead
                ecg_signal = signals[:, 0]
                
                print(f"  Signal length: {len(ecg_signal)} samples")
                print(f"  Annotations: {len(annotation.sample)} beats")
                
                # Enhanced segmentation
                step_size = segment_samples - overlap_samples
                
                for seg_start in range(0, len(ecg_signal) - segment_samples, step_size):
                    seg_end = seg_start + segment_samples
                    segment = ecg_signal[seg_start:seg_end]
                    
                    # Find annotations in this segment
                    segment_annotations = []
                    for ann_idx, ann_sample in enumerate(annotation.sample):
                        if seg_start <= ann_sample < seg_end:
                            beat_type = annotation.symbol[ann_idx]
                            segment_annotations.append(beat_type)
                    
                    if len(segment_annotations) > 0:
                        # Get dominant beat type
                        beat_counts = {}
                        for beat in segment_annotations:
                            condition = self.beat_to_condition.get(beat, 'Unknown')
                            beat_counts[condition] = beat_counts.get(condition, 0) + 1
                        
                        dominant_condition = max(beat_counts, key=beat_counts.get)
                        
                        if dominant_condition == 'Unknown':
                            continue
                        
                        # Extract features
                        features = self.extract_advanced_features(segment, sampling_rate)
                        
                        all_features.append(list(features.values()))
                        all_labels.append(dominant_condition)
                        all_raw_segments.append(segment)  # Store raw segment
                        record_info.append({
                            'record': record,
                            'segment_start': seg_start / sampling_rate,
                            'beats_in_segment': len(segment_annotations),
                            'dominant_condition': dominant_condition
                        })
                
            except Exception as e:
                print(f"  Error processing record {record}: {e}")
                continue
        
        print(f"\nSuccessfully processed {len(all_features)} segments")
        
        if len(all_features) == 0:
            raise ValueError("No valid segments found. Check your dataset files.")
        
        # Store feature names
        sample_features = self.extract_advanced_features(ecg_signal[:sampling_rate*5], sampling_rate)
        self.feature_names = list(sample_features.keys())
        
        # Convert to numpy arrays
        X_features = np.array(all_features)
        X_raw = np.array(all_raw_segments)
        y = np.array(all_labels)
        
        # Print dataset statistics
        self._print_dataset_stats(y)
        
        return X_features, X_raw, y, record_info
    
    def _print_dataset_stats(self, y):
        """Print dataset statistics (UNCHANGED)"""
        labels_series = pd.Series(y)
        print("\nDataset Statistics:")
        print(f"Total segments: {len(y)}")
        print(f"Features per segment: {len(self.feature_names) if self.feature_names else 'Unknown'}")
        print(f"Unique conditions: {len(labels_series.unique())}")
        
        print("\nCondition distribution:")
        condition_counts = labels_series.value_counts()
        for condition, count in condition_counts.items():
            percentage = (count / len(y)) * 100
            severity = self.condition_info.get(condition, {}).get('severity_score', 0)
            print(f"  {condition}: {count} ({percentage:.1f}%) [Severity: {severity}/10]")
    
    # ========== NEW: MODEL 1 - DEEP LEARNING FOR ANOMALY DETECTION ==========
    
    def build_lstm_model(self, sequence_length=3600, n_features=1):
        """Build LSTM model for real-time anomaly detection"""
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(sequence_length, n_features)),
            BatchNormalization(),
            Dropout(0.3),
            LSTM(32, return_sequences=False),
            BatchNormalization(), 
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_cnn_model(self, sequence_length=3600, n_features=1):
        """Build CNN model for real-time anomaly detection"""
        model = Sequential([
            Conv1D(64, kernel_size=5, activation='relu', input_shape=(sequence_length, n_features)),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Conv1D(32, kernel_size=3, activation='relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Conv1D(16, kernel_size=3, activation='relu'),
            BatchNormalization(),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def prepare_deep_learning_data(self, X_raw, y):
        """Prepare data for deep learning models"""
        # Create binary labels for anomaly detection
        # Normal Sinus Rhythm = 0 (normal), everything else = 1 (anomaly)
        y_binary = np.array([0 if label == 'Normal Sinus Rhythm' else 1 for label in y])
        
        # Reshape raw segments for neural networks
        X_reshaped = X_raw.reshape(X_raw.shape[0], X_raw.shape[1], 1)
        
        return X_reshaped, y_binary
    
    def train_model1_anomaly_detection(self, X_raw, y):
        """Train Model 1: LSTM/CNN for real-time anomaly detection"""
        print("Training Model 1: LSTM/CNN for Real-time Anomaly Detection")
        
        # Prepare data
        X_deep, y_binary = self.prepare_deep_learning_data(X_raw, y)
        
        # Data split: 70% train, 15% validation, 15% test
        X_temp, X_test, y_temp, y_test = train_test_split(X_deep, y_binary, test_size=0.15, random_state=42, stratify=y_binary)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)  # 0.176 * 0.85 ≈ 0.15
        
        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        print(f"Test set: {X_test.shape}")
        
        # Scale data for deep learning
        X_train_scaled = self.deep_scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
        X_val_scaled = self.deep_scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
        X_test_scaled = self.deep_scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
        
        # Train LSTM Model
        print("\nTraining LSTM Model...")
        self.lstm_model = self.build_lstm_model(X_train.shape[1], 1)
        
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5),
            ModelCheckpoint('best_lstm_model.h5', save_best_only=True)
        ]
        
        lstm_history = self.lstm_model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=50,
            batch_size=16,
            callbacks=callbacks,
            verbose=1
        )
        
        # Train CNN Model
        print("\nTraining CNN Model...")
        self.cnn_model = self.build_cnn_model(X_train.shape[1], 1)
        
        cnn_history = self.cnn_model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=50,
            batch_size=16,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate models
        lstm_test_loss, lstm_test_acc = self.lstm_model.evaluate(X_test_scaled, y_test, verbose=0)
        cnn_test_loss, cnn_test_acc = self.cnn_model.evaluate(X_test_scaled, y_test, verbose=0)
        
        print(f"\nModel 1 Results:")
        print(f"LSTM Test Accuracy: {lstm_test_acc:.4f}")
        print(f"CNN Test Accuracy: {cnn_test_acc:.4f}")
        
        return lstm_history, cnn_history, X_test_scaled, y_test
    
    # ========== ENHANCED MODEL 2 - CLASSICAL ML WITH SVM ADDITION ==========
    
    def train_enhanced_models(self, X_features, y, use_hyperparameter_tuning=False, 
                            use_feature_selection=True, cross_validate=False):
        """Train enhanced ensemble of models including SVM"""
        print("Training Model 2: Enhanced Classical ML Models + SVM")
        
        # Feature selection
        if use_feature_selection and X_features.shape[1] > 20:
            X_features = self._perform_feature_selection(X_features, y)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Data split: 70% train, 15% validation, 15% test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_features, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
        )
        
        # Scaling
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set: {X_train_scaled.shape}")
        print(f"Validation set: {X_val_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        
        # Train models
        models = {}
        
        # Random Forest
        print("\nTraining Random Forest...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        )
        self.rf_model.fit(X_train_scaled, y_train)
        models['Random Forest'] = self.rf_model
        
        # XGBoost
        print("Training XGBoost...")
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1
        )
        self.xgb_model.fit(X_train_scaled, y_train)
        models['XGBoost'] = self.xgb_model
        
        # LightGBM
        print("Training LightGBM...")
        self.lgb_model = LGBMClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, verbose=-1, n_jobs=-1
        )
        self.lgb_model.fit(X_train_scaled, y_train)
        models['LightGBM'] = self.lgb_model
        
        # NEW: SVM
        print("Training SVM...")
        self.svm_model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42
        )
        self.svm_model.fit(X_train_scaled, y_train)
        models['SVM'] = self.svm_model
        
        # Enhanced Ensemble (including SVM)
        print("Creating Enhanced Ensemble...")
        self.ensemble_model = VotingClassifier([
            ('rf', self.rf_model),
            ('xgb', self.xgb_model),
            ('lgb', self.lgb_model),
            ('svm', self.svm_model)
        ], voting='soft')
        self.ensemble_model.fit(X_train_scaled, y_train)
        models['Enhanced Ensemble'] = self.ensemble_model
        
        # Evaluation
        print("\nModel Evaluation:")
        for name, model in models.items():
            self._evaluate_model(X_test_scaled, y_test, name, model)
        
        # Feature importance
        self._analyze_feature_importance()
        
        return X_test_scaled, y_test, models
    
    def _perform_feature_selection(self, X, y):
        """Perform feature selection (UNCHANGED)"""
        print("Performing feature selection...")
        
        selector = SelectKBest(f_classif, k=min(30, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        
        selected_features = selector.get_support(indices=True)
        if self.feature_names:
            selected_names = [self.feature_names[i] for i in selected_features]
            print(f"Selected {len(selected_names)} features out of {len(self.feature_names)}")
            self.feature_names = selected_names
        
        return X_selected
    
    def _evaluate_model(self, X_test, y_test, model_name, model):
        """Enhanced model evaluation (UNCHANGED)"""
        try:
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"\n{model_name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            
            # Detailed classification report
            print(f"Classification Report:")
            print(classification_report(y_test, y_pred, 
                                      target_names=self.label_encoder.classes_,
                                      zero_division=0))
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
    
    def _analyze_feature_importance(self):
        """Analyze feature importance (UNCHANGED)"""
        if not self.feature_names or not self.rf_model:
            return
        
        print("\nFeature Importance Analysis:")
        
        # Random Forest importance
        rf_importance = self.rf_model.feature_importances_
        self.feature_importance_scores['Random Forest'] = rf_importance
        
        # Top 10 features
        top_indices = np.argsort(rf_importance)[-10:]
        print("\nTop 10 Random Forest Features:")
        for i, idx in enumerate(reversed(top_indices)):
            feature_name = self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx}"
            print(f"{i+1:2d}. {feature_name:30s} : {rf_importance[idx]:.4f}")
    
    # ========== REAL-TIME MONITORING INTEGRATION ==========
    
    def real_time_anomaly_detection(self, ecg_sample):
        """Real-time anomaly detection using trained LSTM/CNN models"""
        if self.lstm_model is None or self.cnn_model is None:
            raise ValueError("Deep learning models not trained. Please train Model 1 first.")
        
        # Add sample to buffer
        self.realtime_buffer.append(ecg_sample)
        
        # Need at least 3600 samples for prediction (10 seconds at 360 Hz)
        if len(self.realtime_buffer) < 3600:
            return {
                "status": "collecting_data", 
                "samples_collected": len(self.realtime_buffer),
                "samples_needed": 3600 - len(self.realtime_buffer),
                "anomaly_score": 0.0, 
                "alert": False
            }
        
        # Get last 3600 samples
        sequence = np.array(list(self.realtime_buffer)[-3600:])
        sequence_scaled = self.deep_scaler.transform(sequence.reshape(-1, 1))
        sequence_reshaped = sequence_scaled.reshape(1, 3600, 1)
        
        # Get predictions from both models
        lstm_pred = self.lstm_model.predict(sequence_reshaped, verbose=0)[0][0]
        cnn_pred = self.cnn_model.predict(sequence_reshaped, verbose=0)[0][0]
        
        # Ensemble prediction (weighted average)
        anomaly_score = (0.6 * lstm_pred + 0.4 * cnn_pred)  # LSTM weighted higher
        is_anomaly = anomaly_score > self.anomaly_threshold
        
        return {
            "status": "monitoring",
            "anomaly_score": float(anomaly_score),
            "lstm_score": float(lstm_pred),
            "cnn_score": float(cnn_pred),
            "alert": bool(is_anomaly),
            "confidence": float(max(lstm_pred, cnn_pred)),
            "timestamp": time.time()
        }
    
    def real_time_disease_classification(self, ecg_segment, sampling_rate=360):
        """Real-time disease classification using extracted features"""
        if self.ensemble_model is None:
            raise ValueError("Classical models not trained. Please train Model 2 first.")
        
        # Extract features from ECG segment
        features = self.extract_advanced_features(ecg_segment, sampling_rate)
        feature_vector = np.array([list(features.values())])
        
        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Get predictions from all models
        rf_pred = self.rf_model.predict(feature_vector_scaled)[0]
        xgb_pred = self.xgb_model.predict(feature_vector_scaled)[0] 
        lgb_pred = self.lgb_model.predict(feature_vector_scaled)[0]
        svm_pred = self.svm_model.predict(feature_vector_scaled)[0]
        ensemble_pred = self.ensemble_model.predict(feature_vector_scaled)[0]
        
        # Get probabilities
        rf_proba = self.rf_model.predict_proba(feature_vector_scaled)[0]
        ensemble_proba = self.ensemble_model.predict_proba(feature_vector_scaled)[0]
        svm_proba = self.svm_model.predict_proba(feature_vector_scaled)[0]
        
        # Convert predictions to class names
        final_condition = self.label_encoder.inverse_transform([ensemble_pred])[0]
        final_confidence = np.max(ensemble_proba)
        
        return {
            "predicted_condition": final_condition,
            "confidence": float(final_confidence),
            "individual_predictions": {
                "random_forest": self.label_encoder.inverse_transform([rf_pred])[0],
                "xgboost": self.label_encoder.inverse_transform([xgb_pred])[0], 
                "lightgbm": self.label_encoder.inverse_transform([lgb_pred])[0],
                "svm": self.label_encoder.inverse_transform([svm_pred])[0],
                "ensemble": final_condition
            },
            "probabilities": {
                self.label_encoder.classes_[i]: float(prob) 
                for i, prob in enumerate(ensemble_proba)
            },
            "timestamp": time.time()
        }
    
    # ========== ALL PREVIOUS CLINICAL REPORTING METHODS ==========
    
    def create_clinical_report(self, signal, patient_info=None):
        """Generate comprehensive clinical report (ENHANCED with both models)"""
        if not self.ensemble_model:
            raise ValueError("Models not trained. Please train models first.")
        
        # Model 1: Anomaly Detection
        anomaly_result = None
        if self.lstm_model and self.cnn_model:
            # For short signals, pad or repeat to reach 3600 samples
            if len(signal) < 3600:
                padded_signal = np.tile(signal, int(np.ceil(3600 / len(signal))))[:3600]
            else:
                padded_signal = signal[:3600]
            
            for sample in padded_signal:
                self.real_time_anomaly_detection(sample)
            
            anomaly_result = self.real_time_anomaly_detection(padded_signal[-1])
        
        # Model 2: Disease Classification
        classification_result = self.real_time_disease_classification(signal)
        
        # Get condition information
        final_condition = classification_result["predicted_condition"]
        condition_data = self.condition_info.get(final_condition, {
            'alert': 'UNKNOWN',
            'severity_score': 5,
            'message': f'Condition detected: {final_condition}',
            'clinical_significance': 'Unknown clinical significance',
            'precautions': ['Consult healthcare provider for evaluation'],
            'follow_up': 'Medical evaluation recommended'
        })
        
        # Create comprehensive report
        clinical_report = {
            'patient_info': patient_info or {},
            'analysis_timestamp': pd.Timestamp.now(),
            
            # Model 1 Results
            'anomaly_detection': anomaly_result,
            
            # Model 2 Results  
            'disease_classification': classification_result,
            'primary_diagnosis': final_condition,
            'confidence_level': classification_result["confidence"],
            
            # Clinical Assessment
            'severity_score': condition_data.get('severity_score', 5),
            'alert_level': condition_data['alert'],
            'clinical_message': condition_data['message'],
            'clinical_significance': condition_data.get('clinical_significance', ''),
            'precautions': condition_data['precautions'],
            'follow_up_recommendations': condition_data.get('follow_up', ''),
            
            # Technical Details
            'key_features': self._get_key_clinical_features(self.extract_advanced_features(signal)),
            'quality_indicators': self._assess_signal_quality(signal)
        }
        
        return clinical_report
    
    def _get_key_clinical_features(self, features):
        """Extract clinically relevant features (UNCHANGED)"""
        key_features = {}
        
        # Heart rate assessment
        if 'heart_rate' in features:
            hr = features['heart_rate']
            key_features['heart_rate'] = {
                'value': hr,
                'interpretation': self._interpret_heart_rate(hr)
            }
        
        # HRV assessment
        if 'std_rr' in features:
            hrv = features['std_rr']
            key_features['heart_rate_variability'] = {
                'value': hrv,
                'interpretation': self._interpret_hrv(hrv)
            }
        
        return key_features
    
    def _interpret_heart_rate(self, hr):
        """Interpret heart rate clinically (UNCHANGED)"""
        if hr < 60:
            return "Bradycardia - Heart rate below normal range"
        elif hr > 100:
            return "Tachycardia - Heart rate above normal range"
        else:
            return "Normal heart rate"
    
    def _interpret_hrv(self, hrv):
        """Interpret heart rate variability (UNCHANGED)"""
        if hrv < 20:
            return "Low HRV - May indicate stress or cardiac issues"
        elif hrv > 50:
            return "High HRV - Generally indicates good cardiac health"
        else:
            return "Normal HRV"
    
    def _assess_signal_quality(self, signal):
        """Assess ECG signal quality (UNCHANGED)"""
        quality_indicators = {}
        
        try:
            # Signal to noise ratio estimation
            signal_power = np.mean(signal**2)
            noise_estimate = np.var(np.diff(signal))
            snr = 10 * np.log10(signal_power / noise_estimate) if noise_estimate > 0 else float('inf')
            
            quality_indicators['signal_to_noise_ratio'] = snr
            quality_indicators['signal_quality'] = 'Good' if snr > 20 else 'Fair' if snr > 10 else 'Poor'
            
            # Baseline stability
            baseline_wander = np.std(signal - np.mean(signal))
            quality_indicators['baseline_stability'] = 'Stable' if baseline_wander < 0.1 else 'Unstable'
        except:
            quality_indicators = {
                'signal_to_noise_ratio': 0,
                'signal_quality': 'Unknown',
                'baseline_stability': 'Unknown'
            }
        
        return quality_indicators
    
    def print_clinical_report(self, report):
        """Print formatted clinical report (ENHANCED)"""
        print("\n" + "="*80)
        print("                    COMPREHENSIVE ECG ANALYSIS REPORT")
        print("="*80)
        
        # Patient information
        if report['patient_info']:
            print(f"\nPATIENT INFORMATION:")
            for key, value in report['patient_info'].items():
                print(f"   {key.title()}: {value}")
        
        # Analysis summary
        print(f"\nANALYSIS SUMMARY:")
        print(f"   Analysis Date/Time: {report['analysis_timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Model 1 Results
        if report['anomaly_detection']:
            print(f"\nMODEL 1 - ANOMALY DETECTION:")
            anomaly = report['anomaly_detection']
            print(f"   Status: {anomaly['status']}")
            if anomaly['status'] == 'monitoring':
                print(f"   Anomaly Score: {anomaly['anomaly_score']:.3f}")
                print(f"   LSTM Score: {anomaly['lstm_score']:.3f}")
                print(f"   CNN Score: {anomaly['cnn_score']:.3f}")
                print(f"   Alert: {'YES' if anomaly['alert'] else 'NO'}")
        
        # Model 2 Results
        print(f"\nMODEL 2 - DISEASE CLASSIFICATION:")
        classification = report['disease_classification']
        print(f"   Primary Diagnosis: {classification['predicted_condition']}")
        print(f"   Confidence: {classification['confidence']:.3f}")
        
        print(f"   Individual Model Predictions:")
        for model, prediction in classification['individual_predictions'].items():
            print(f"      {model.replace('_', ' ').title()}: {prediction}")
        
        # Clinical Assessment
        print(f"\nCLINICAL ASSESSMENT:")
        print(f"   Severity Score: {report['severity_score']}/10")
        print(f"   Alert Level: {report['alert_level']}")
        print(f"   Clinical Message: {report['clinical_message']}")
        print(f"   Clinical Significance: {report['clinical_significance']}")
        
        # Key clinical features
        print(f"\nKEY CLINICAL FINDINGS:")
        for feature_name, feature_data in report['key_features'].items():
            print(f"   {feature_name.replace('_', ' ').title()}: {feature_data['value']:.2f}")
            print(f"      → {feature_data['interpretation']}")
        
        # Signal quality
        print(f"\nSIGNAL QUALITY ASSESSMENT:")
        for indicator, value in report['quality_indicators'].items():
            print(f"   {indicator.replace('_', ' ').title()}: {value}")
        
        # Recommendations
        print(f"\nCLINICAL RECOMMENDATIONS:")
        for i, precaution in enumerate(report['precautions'], 1):
            print(f"   {i}. {precaution}")
        
        print(f"\nFOLLOW-UP:")
        print(f"   {report['follow_up_recommendations']}")
        
        print("="*80)
        print("IMPORTANT: This analysis is for educational/research purposes only.")
        print("    Always consult qualified medical professionals for clinical decisions.")
        print("="*80)
    
    # ========== MODEL SAVING/LOADING ==========
    
    def save_enhanced_models(self, filepath_prefix="enhanced_ecg_system"):
        """Save all trained models and metadata"""
        import pickle
        
        # Save classical ML models
        model_data = {
            'rf_model': self.rf_model,
            'xgb_model': self.xgb_model,
            'lgb_model': self.lgb_model,
            'svm_model': self.svm_model,
            'ensemble_model': self.ensemble_model,
            'scaler': self.scaler,
            'deep_scaler': self.deep_scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'condition_info': self.condition_info,
            'beat_to_condition': self.beat_to_condition,
            'feature_importance_scores': self.feature_importance_scores,
            'use_advanced_features': self.use_advanced_features,
            'use_deep_learning': self.use_deep_learning,
            'anomaly_threshold': self.anomaly_threshold
        }
        
        with open(f"{filepath_prefix}_classical.pkl", 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save deep learning models
        if self.lstm_model:
            self.lstm_model.save(f"{filepath_prefix}_lstm.h5")
        if self.cnn_model:
            self.cnn_model.save(f"{filepath_prefix}_cnn.h5")
        
        print(f"Enhanced models saved with prefix: {filepath_prefix}")
    
    def load_enhanced_models(self, filepath_prefix="enhanced_ecg_system"):
        """Load enhanced models"""
        import pickle
        
        try:
            # Load classical ML models
            with open(f"{filepath_prefix}_classical.pkl", 'rb') as f:
                model_data = pickle.load(f)
            
            self.rf_model = model_data['rf_model']
            self.xgb_model = model_data['xgb_model']
            self.lgb_model = model_data.get('lgb_model')
            self.svm_model = model_data.get('svm_model')
            self.ensemble_model = model_data.get('ensemble_model')
            self.scaler = model_data['scaler']
            self.deep_scaler = model_data.get('deep_scaler', StandardScaler())
            self.label_encoder = model_data['label_encoder']
            self.feature_names = model_data['feature_names']
            self.condition_info = model_data.get('condition_info', self.condition_info)
            self.beat_to_condition = model_data.get('beat_to_condition', self.beat_to_condition)
            self.feature_importance_scores = model_data.get('feature_importance_scores', {})
            self.use_advanced_features = model_data.get('use_advanced_features', True)
            self.use_deep_learning = model_data.get('use_deep_learning', False)
            self.anomaly_threshold = model_data.get('anomaly_threshold', 0.5)
            
            # Load deep learning models
            try:
                import tensorflow as tf
                self.lstm_model = tf.keras.models.load_model(f"{filepath_prefix}_lstm.h5")
                self.cnn_model = tf.keras.models.load_model(f"{filepath_prefix}_cnn.h5")
                print("Deep learning models loaded successfully")
            except:
                print("Deep learning models not found or failed to load")
            
            print(f"Enhanced models loaded from {filepath_prefix}")
        except Exception as e:
            print(f"Error loading models: {e}")


# ========== ENHANCED MAIN FUNCTION ==========

def enhanced_main():
    """Main function combining all previous features with new AI models"""
    print("Enhanced ECG AI System with LSTM/CNN + RF/SVM")
    print("=" * 60)
    
    # Configuration
    print("Configuration Options:")
    use_advanced_features = input("Use advanced features? (y/n, default=y): ").strip().lower() != 'n'
    use_deep_learning = input("Include deep learning? (y/n, default=y): ").strip().lower() != 'n'
    
    # Initialize analyzer
    ai_system = EnhancedECGAISystem(
        use_advanced_features=use_advanced_features,
        use_deep_learning=use_deep_learning
    )
    
    # Dataset path
    dataset_path = input("\nEnter the path to your MIT-BIH dataset directory (leave blank to auto-detect): ").strip()
    dataset_path = dataset_path.strip('"').strip("'")
    if not dataset_path:
        dataset_path = get_default_dataset_path()
    
    if not os.path.exists(dataset_path):
        print(f"Directory not found: {dataset_path}")
        return
    
    try:
        # Load dataset
        print(f"\nLoading dataset...")
        use_full_dataset = input("Use full dataset? (y/n, default=n): ").strip().lower() == 'y'
        max_records = None if use_full_dataset else 3
        
        X_features, X_raw, y, record_info = ai_system.load_mit_bih_dataset(
            dataset_path=dataset_path,
            max_records=max_records,
            segment_length=10,
            overlap_ratio=0.5
        )
        
        if len(X_features) == 0:
            print("No data loaded. Please check your dataset files.")
            return
        
        # Training Model 1: Deep Learning for Anomaly Detection
        if use_deep_learning:
            print(f"\n" + "="*60)
            lstm_history, cnn_history, X_test_deep, y_test_deep = ai_system.train_model1_anomaly_detection(X_raw, y)
        
        # Training Model 2: Enhanced Classical ML with SVM
        print(f"\n" + "="*60)  
        X_test_classical, y_test_classical, models = ai_system.train_enhanced_models(
            X_features, y,
            use_hyperparameter_tuning=False,
            use_feature_selection=True
        )
        
        # Save models
        print(f"\n" + "="*60)
        ai_system.save_enhanced_models('trained_enhanced_ecg_system')
        
        # Clinical demonstration
        print(f"\nClinical Analysis Demonstration:")
        
        sample_patient = {
            'patient_id': 'DEMO_001',
            'age': 65,
            'gender': 'M'
        }
        
        # Use actual segment from dataset
        test_signal = X_raw[0] if len(X_raw) > 0 else np.random.normal(0, 1, 3600)
        
        # Create comprehensive clinical report
        clinical_report = ai_system.create_clinical_report(test_signal, sample_patient)
        ai_system.print_clinical_report(clinical_report)
        
        # Summary
        print(f"\nTraining Complete!")
        print(f"Dataset: {len(X_features)} segments from {len(set(info['record'] for info in record_info))} records")
        print(f"Features: {X_features.shape[1]}")
        print(f"Models Trained:")
        if use_deep_learning:
            print(f"  - LSTM (Anomaly Detection)")
            print(f"  - CNN (Anomaly Detection)")
        print(f"  - Random Forest")
        print(f"  - XGBoost") 
        print(f"  - LightGBM")
        print(f"  - SVM")
        print(f"  - Enhanced Ensemble")
        print(f"Saved as: trained_enhanced_ecg_system")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    enhanced_main()