import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")

BASE_DIR = Path(__file__).resolve().parent.parent

class Config:
    DATA_DIR = BASE_DIR / "data"
    RAW_MIDI_DIR = DATA_DIR / "raw" / "midi_files"
    PROCESSED_DIR = DATA_DIR / "processed"

    MODELS_DIR = BASE_DIR / "models"
    OUTPUTS_DIR = BASE_DIR / "outputs"
    GENERATED_MUSIC_DIR = OUTPUTS_DIR / "generated_music"
    VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"
    NOTEBOOKS_DIR = BASE_DIR / "notebooks"

    MIDI_PITCH_RANGE = (0, 127)
    VOCAB_SIZE = 128
    SEQUENCE_LENGTH = 50
    BATCH_SIZE = 64
    EPOCHS = 100
    LEARNING_RATE = 0.001
    TEMPERATURE = 0.7

    VALIDATION_SPLIT = 0.2
    DROPOUT_RATE = 0.3
    LSTM_UNITS = 256
    NUM_LSTM_LAYERS = 2
    EMBEDDING_DIM = 128

    GENERATION_LENGTH = 500
    TOP_K = 10
    TOP_P = 0.95

    DEFAULT_BPM = 120
    DEFAULT_TIME_SIGNATURE = (4, 4)

    SYNTHETIC_NUM_FILES = 50
    SYNTHETIC_NOTES_PER_FILE = (80, 300)

    N_STYLES = ["classical", "jazz", "pop"]

    os.makedirs(RAW_MIDI_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(GENERATED_MUSIC_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)

config = Config()
