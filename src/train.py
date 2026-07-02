import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import config
from src.data_loader import (
    process_all_midi_files, save_processed_data, load_processed_data,
    generate_synthetic_midi, get_dataset_statistics
)
from src.model import MusicLSTM
from src.visualization import plot_training_history


def generate_and_preprocess_data(style="classical", force_reprocess=False):
    processed_prefix = f"music_data_{style}"

    if not force_reprocess:
        try:
            data, metadata = load_processed_data(processed_prefix)
            if data["X_pitch"].size > 0:
                print(f"Loaded existing processed data for {style}")
                return data, metadata
        except (FileNotFoundError, ValueError):
            print(f"No existing data found for {style}, generating synthetic data...")

    print(f"Generating synthetic {style} MIDI data...")
    midi_files = generate_synthetic_midi(style=style, num_files=config.SYNTHETIC_NUM_FILES)

    print("Processing MIDI files...")
    data, stats = process_all_midi_files(midi_files)

    if data["X_pitch"].size == 0:
        raise RuntimeError(f"No training data generated for style: {style}")

    save_processed_data(data, stats, processed_prefix)
    print(f"Preprocessed data saved. Stats: {stats}")

    metadata_path = config.PROCESSED_DIR / f"{processed_prefix}_metadata.json"
    with open(metadata_path) as f:
        metadata = json.load(f)

    return data, metadata


def prepare_training_data(data):
    X_pitch = data["X_pitch"]
    X_dur = data["X_dur"]
    X_vel = data["X_vel"]
    y_pitch = data["y_pitch"]
    y_dur = data["y_dur"]
    y_vel = data["y_vel"]

    X = {
        "pitch_input": X_pitch,
        "dur_input": X_dur,
        "vel_input": X_vel,
    }
    y = {
        "pitch_output": y_pitch,
        "dur_output": y_dur,
        "vel_output": y_vel,
    }
    return X, y


def train_model(style="classical", force_reprocess=False, epochs=None, batch_size=None):
    print(f"\n{'='*60}")
    print(f"Training model for style: {style}")
    print(f"{'='*60}")

    data, metadata = generate_and_preprocess_data(style, force_reprocess)

    dataset_stats = get_dataset_statistics(data)
    print(f"Dataset statistics: {dataset_stats['total_sequences']} sequences, "
          f"{dataset_stats['unique_pitches']} unique pitches")

    X, y = prepare_training_data(data)

    music_model = MusicLSTM()
    music_model.build()
    music_model.summary()

    model_path = config.MODELS_DIR / f"trained_model_{style}.keras"
    callbacks = music_model.get_callbacks(model_path)

    print(f"\nStarting training for {style}...")
    history = music_model.train(
        X, y,
        epochs=epochs or config.EPOCHS,
        batch_size=batch_size or config.BATCH_SIZE,
        callbacks_list=callbacks,
        model_path=model_path,
    )

    final_path = config.MODELS_DIR / f"trained_model_{style}_final.keras"
    music_model.save(final_path)

    fig = plot_training_history(history)
    plot_path = config.VISUALIZATIONS_DIR / f"training_history_{style}.png"
    fig.savefig(str(plot_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training history plot saved to {plot_path}")

    print(f"\n{'='*60}")
    print(f"Training complete for {style}!")
    print(f"Model saved: {final_path}")
    print(f"Best model: {model_path}")
    print(f"{'='*60}")

    return music_model, history


def train_all_styles(force_reprocess=False, epochs=None, batch_size=None):
    models = {}
    histories = {}

    for style in config.N_STYLES:
        model, history = train_model(style, force_reprocess, epochs, batch_size)
        models[style] = model
        histories[style] = history

    print("\n\nAll styles trained successfully!")
    for style in config.N_STYLES:
        model_path = config.MODELS_DIR / f"trained_model_{style}_final.keras"
        print(f"  {style.capitalize()}: {model_path}")

    return models, histories


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train music generation models")
    parser.add_argument("--style", choices=config.N_STYLES + ["all"], default="all",
                        help="Music style to train")
    parser.add_argument("--force", action="store_true", help="Force reprocess data")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size")

    args = parser.parse_args()

    if args.style == "all":
        train_all_styles(
            force_reprocess=args.force,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    else:
        train_model(
            style=args.style,
            force_reprocess=args.force,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
