# AI Music Generation System

**CodeAlpha AI Internship - Task 3**

Deep learning-powered LSTM neural network for generating original musical compositions in Classical, Jazz, and Pop styles.

## Overview

This system uses multi-output LSTM (Long Short-Term Memory) neural networks to learn musical patterns from MIDI data and generate novel compositions. The model simultaneously predicts pitch (0-127), note duration, and velocity, enabling rich, expressive music generation with controllable creativity via multiple sampling strategies.

The project features a complete pipeline: synthetic data generation, MIDI preprocessing, multi-output LSTM training, music generation with 4 sampling strategies, and a Streamlit web interface for interactive use.

## Features

- Multi-style generation: Classical, Jazz, Pop
- Multi-output LSTM predicting pitch, duration, and velocity simultaneously
- 4 sampling strategies: Greedy, Temperature, Top-K, Top-P (Nucleus)
- Synthetic MIDI data generation for training (no external dataset required)
- Real MIDI file support: place `.mid` files in `data/raw/midi_files/` to train on real data
- Interactive Streamlit web UI with real-time generation controls
- MIDI file download for all generated music
- Piano roll visualization with velocity color mapping
- Dataset statistics and distribution analysis
- Training history visualization (loss, accuracy, learning rate curves)
- Model checkpointing, early stopping, and learning rate scheduling
- Model architecture and metadata serialization
- Configurable sequence length, embedding dimensions, and network depth
- Jupyter notebooks for exploratory data analysis and training
- Cross-platform: runs on Windows, macOS, Linux

## Architecture

```
Input (50 timesteps x 3 features: pitch, duration, velocity)
        │
    ┌───┴───┐
    │ Embed │ 128-dim pitch embedding
    └───┬───┘
        │
    ┌───┴───┐
    │ LSTM  │ 256 units, return sequences
    └───┬───┘
        │
    ┌───┴───┐
    │Dropout│ 0.3
    └───┬───┘
        │
    ┌───┴───┐
    │ LSTM  │ 256 units
    └───┬───┘
        │
    ┌───┴───┐
    │Dropout│ 0.3
    └───┬───┘
        │
    ┌───┴──────────┬──────────┐
    │              │          │
┌───▼───┐    ┌────▼────┐ ┌───▼────┐
│ Dense │    │  Dense  │ │  Dense │
│ 256→128│   │  64→1   │ │  64→1  │
│Softmax│    │ Sigmoid │ │ Sigmoid│
└───┬───┘    └────┬────┘ └───┬────┘
    │              │          │
    Pitch         Duration  Velocity
   (0-127)        (0-1)     (0-1)
```

### Sampling Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **Greedy** | Always selects the highest probability note | Structured, predictable output |
| **Temperature** | Scales logits by T before softmax (T>1 = more random, T<1 = more deterministic) | Balanced creativity |
| **Top-K** | Samples only from the K most likely notes | Controlled diversity |
| **Top-P (Nucleus)** | Samples from the smallest set with cumulative probability >= P | Adaptive, context-aware |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | Keras 3 + JAX backend |
| MIDI Processing | music21 |
| Web Interface | Streamlit |
| Visualization | Matplotlib, Librosa |
| Data Handling | NumPy, Pandas, scikit-learn |
| Development | Jupyter Notebooks |

## Project Structure

```
music-generation-ai/
├── src/                          # Core source modules
│   ├── config.py                 # Hyperparameters and file paths
│   ├── data_loader.py            # MIDI parsing, preprocessing, synthetic data generation
│   ├── model.py                  # Multi-output LSTM model architecture
│   ├── train.py                  # Training pipeline with callbacks
│   ├── generate.py               # Music generation engine with sampling strategies
│   ├── midi_utils.py             # MIDI conversion, validation, and utilities
│   └── visualization.py          # Plotting functions for analysis and results
├── app.py                        # Streamlit web application
├── data/
│   ├── raw/midi_files/           # MIDI dataset (synthetic + user-provided)
│   └── processed/                # Preprocessed training sequences (.npy)
├── models/                       # Trained model weights and metadata
│   ├── trained_model_*.keras     # Trained models for each style
│   └── training_history.json     # Loss/accuracy history
├── notebooks/
│   ├── 01_data_exploration.ipynb # Dataset EDA
│   ├── 02_data_preprocessing.ipynb # MIDI processing walkthrough
│   └── 03_model_training.ipynb   # Training pipeline
├── outputs/
│   ├── generated_music/          # Generated .mid sample files
│   └── visualizations/           # Training plots, piano rolls, distributions
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git exclusion rules
└── README.md                     # This file
```

## Installation

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/BerattCelikk/CodeAlpha_Task3_Music_Generation_AI.git
cd CodeAlpha_Task3_Music_Generation_AI

# Install dependencies
pip install -r requirements.txt

# Set Keras backend to JAX (recommended for performance)
$env:KERAS_BACKEND="jax"   # Windows PowerShell
# export KERAS_BACKEND=jax # Linux/macOS
```

## Usage

### 1. Quick Start - Run the Web Interface

```bash
streamlit run app.py
```

The app will automatically load existing trained models. Generate music immediately with the default settings.

### 2. Train Models

Train all three style models:

```bash
python -m src.train --style all --epochs 50
```

Or train a specific style:

```bash
python -m src.train --style classical --epochs 50
python -m src.train --style jazz --epochs 50
python -m src.train --style pop --epochs 50
```

Options:
- `--style` : `classical`, `jazz`, `pop`, or `all`
- `--epochs` : Number of training epochs (default: 100)
- `--batch-size` : Batch size (default: 64)
- `--force` : Force reprocess data from scratch

### 3. Generate Music Programmatically

```python
from src.generate import MusicGenerator, create_seed_sequence
from src.midi_utils import save_midi

gen = MusicGenerator()
gen.load_model("classical")

seed = create_seed_sequence("classical")
pitches, durations, velocities = gen.generate(
    style="classical",
    length=500,
    temperature=0.8,
    strategy="temperature"
)

save_midi(pitches, durations, velocities, "my_generation.mid")
```

### 4. Custom MIDI Dataset

Place your own `.mid` files in `data/raw/midi_files/` and retrain:

```bash
python -m src.train --style classical --epochs 100 --force
```

## Dataset

The system includes a synthetic data generator that creates stylistically appropriate MIDI files:

- **Classical** (50 files): Scale-based melodies with varied durations and dynamic contrasts
- **Jazz** (50 files): Blues scales, swing rhythms, and 7th chord arpeggios
- **Pop** (50 files): Chord progressions with melodic patterns and consistent beats

For production use, replace `data/raw/midi_files/` with real MIDI corpora (classical MIDI from piano-midi.de, jazz MIDI datasets from Kaggle, etc.).

### Dataset Statistics

| Metric | Classical | Jazz | Pop |
|--------|-----------|------|-----|
| Sequences | ~2,500 | ~6,000 | ~5,000 |
| Unique Pitches | 25+ | 30+ | 25+ |
| Pitch Range | 48-96 | 48-96 | 48-96 |

## Model Training

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Sequence Length | 50 notes |
| Embedding Dimension | 128 |
| LSTM Units | 256 per layer |
| LSTM Layers | 2 |
| Dropout Rate | 0.3 |
| Batch Size | 64 |
| Optimizer | Adam (lr=0.001, ReduceLROnPlateau) |
| Early Stopping Patience | 10 epochs |
| Validation Split | 20% |

### Training Performance

Training on synthetic data (~50 files, ~10 epochs):
- Loss reduction: 4.85 → 1.88 (61% improvement)
- Pitch accuracy: ~6% → ~39%
- Duration MAE: 0.30 → 0.09
- Velocity MAE: 0.14 → 0.08
- Training time: ~35 seconds per style (15 files, 10 epochs, CPU)

## Sample Outputs

Generated MIDI files are in `outputs/generated_music/`:
- `sample_classical_500.mid` - Classical-style 500-note piece
- `sample_jazz_500.mid` - Jazz-style 500-note piece
- `sample_pop_500.mid` - Pop-style 500-note piece

Visualizations in `outputs/visualizations/`:
- `training_history.png` - Loss and accuracy curves
- `piano_roll_*.png` - Piano roll visualizations
- `pitch_distribution_*.png` - Pitch frequency histograms
- `dataset_statistics_*.png` - Comprehensive data analysis

## Results

### Generation Quality

The model learns style-specific patterns:
- **Classical**: Scale-based motion, varied durations, wide pitch range
- **Jazz**: Chromatic approaches, blue notes, syncopated rhythms
- **Pop**: Repetitive melodic patterns, chord-based structures

### Sampling Strategy Comparison

| Strategy | Diversity | Coherence | Best For |
|----------|-----------|-----------|----------|
| Greedy | Low | High | Structure |
| Temperature (0.7) | Medium | High | General use |
| Top-K (k=10) | Medium | Medium | Controlled variety |
| Top-P (p=0.95) | High | Medium | Creative exploration |

## Future Improvements

- Multi-model ensemble for hybrid style generation
- Real-time note-by-note generation with Streamlit audio
- REST API server (FastAPI/Flask) for remote generation
- Transfer learning from pre-trained music models (Google Magenta)
- Attention mechanisms for long-term structure
- Conditional generation on chord progressions
- Sheet music rendering with LilyPond or MuseScore
- WAV audio synthesis via FluidSynth soundfonts
- TensorBoard integration for advanced training monitoring

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'keras'` | Run `pip install -r requirements.txt` |
| `KERAS_BACKEND` not set | Set environment variable: `$env:KERAS_BACKEND="jax"` |
| `No trained model found` | Run `python -m src.train --style all --epochs 10` |
| Streamlit won't start | Ensure streamlit is installed: `pip install streamlit` |
| MIDI files not generating | Check `outputs/generated_music/` directory exists |
| Music sounds random | Train with more epochs or lower temperature |
| Slow training | Reduce `SYNTHETIC_NUM_FILES` in `config.py` or use GPU |

## License

MIT License - see below for details.

```
MIT License

Copyright (c) 2026 Berat Celik

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Author

**Berat Celik** - CodeAlpha AI Internship

- GitHub: [@BerattCelikk](https://github.com/BerattCelikk)
- Project: [CodeAlpha_Task3_Music_Generation_AI](https://github.com/BerattCelikk/CodeAlpha_Task3_Music_Generation_AI)
