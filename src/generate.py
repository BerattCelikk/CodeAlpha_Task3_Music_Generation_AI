import os
import random
import numpy as np
import json

from src.config import config
from src.model import MusicLSTM


def temperature_sampling(probabilities, temperature=1.0):
    probabilities = np.asarray(probabilities).astype(np.float64)
    probabilities = np.log(probabilities + 1e-10) / max(temperature, 0.01)
    probabilities = np.exp(probabilities)
    probabilities = probabilities / np.sum(probabilities)
    return probabilities


def top_k_sampling(probabilities, k=10):
    probabilities = np.asarray(probabilities).astype(np.float64)
    if k >= len(probabilities):
        return probabilities / np.sum(probabilities)
    indices = np.argpartition(probabilities, -k)[-k:]
    mask = np.zeros_like(probabilities)
    mask[indices] = 1
    probabilities = probabilities * mask
    probabilities = probabilities / np.sum(probabilities)
    return probabilities


def top_p_sampling(probabilities, p=0.95):
    probabilities = np.asarray(probabilities).astype(np.float64)
    sorted_indices = np.argsort(probabilities)[::-1]
    sorted_probs = probabilities[sorted_indices]
    cumulative_probs = np.cumsum(sorted_probs)
    cutoff_idx = np.where(cumulative_probs >= p)[0][0]
    mask = np.zeros_like(probabilities)
    mask[sorted_indices[:cutoff_idx + 1]] = 1
    probabilities = probabilities * mask
    probabilities = probabilities / np.sum(probabilities)
    return probabilities


def sample_from_distribution(probabilities, strategy="temperature",
                              temperature=1.0, k=10, p=0.95):
    if strategy == "greedy":
        return int(np.argmax(probabilities))

    if strategy == "temperature":
        probs = temperature_sampling(probabilities, temperature)
    elif strategy == "top_k":
        probs = top_k_sampling(probabilities, k)
    elif strategy == "top_p":
        probs = top_p_sampling(probabilities, p)
    else:
        probs = probabilities / np.sum(probabilities)

    return int(np.random.choice(len(probs), p=probs))


def create_seed_sequence(style="classical", length=None):
    if length is None:
        length = config.SEQUENCE_LENGTH

    style_seeds = {
        "classical": {
            "pitches": [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79],
            "durations": [0.5, 1.0, 0.5, 1.0, 0.5, 0.25, 0.25, 0.5],
            "velocity": 0.6,
        },
        "jazz": {
            "pitches": [60, 63, 65, 66, 67, 70, 72, 75, 77, 78],
            "durations": [0.5, 0.5, 0.75, 0.25, 0.5, 0.5, 1.0, 0.5, 0.25],
            "velocity": 0.7,
        },
        "pop": {
            "pitches": [60, 62, 64, 65, 67, 69, 71, 72, 74, 76],
            "durations": [0.5, 0.5, 1.0, 0.5, 0.5, 1.0, 0.75, 0.25, 0.5],
            "velocity": 0.65,
        },
    }

    seed = style_seeds.get(style, style_seeds["classical"])

    pitches = np.zeros(length, dtype=np.int32)
    durations = np.zeros(length, dtype=np.float32)
    velocities = np.zeros(length, dtype=np.float32)

    for i in range(length):
        pitches[i] = random.choice(seed["pitches"]) + random.choice([-12, 0, 0, 12])
        pitches[i] = np.clip(pitches[i], 0, 127)
        durations[i] = random.choice(seed["durations"])
        durations[i] = np.log1p(durations[i]) / np.log1p(16.0)
        velocities[i] = seed["velocity"] + random.uniform(-0.1, 0.1)
        velocities[i] = np.clip(velocities[i], 0.0, 1.0)

    return pitches, durations, velocities


def generate_music(model, seed_sequence=None, length=None, temperature=1.0,
                   strategy="temperature", k=10, p=0.95, style="classical"):
    if length is None:
        length = config.GENERATION_LENGTH

    seq_length = config.SEQUENCE_LENGTH

    if seed_sequence is not None:
        seed_pitches, seed_durations, seed_velocities = seed_sequence
    else:
        seed_pitches, seed_durations, seed_velocities = create_seed_sequence(style)

    seed_pitches = seed_pitches.astype(np.int32)
    seed_durations = seed_durations.astype(np.float32)
    seed_velocities = seed_velocities.astype(np.float32)

    generated_pitches = list(seed_pitches)
    generated_durations = list(seed_durations)
    generated_velocities = list(seed_velocities)

    for _ in range(length):
        input_pitch = np.array([generated_pitches[-seq_length:]])
        input_dur = np.array([generated_durations[-seq_length:]])
        input_vel = np.array([generated_velocities[-seq_length:]])

        X_pred = {
            "pitch_input": input_pitch,
            "dur_input": input_dur,
            "vel_input": input_vel,
        }

        raw_preds = model.model.predict(X_pred, verbose=0)

        pitch_idx = sample_from_distribution(
            raw_preds["pitch_output"][0],
            strategy=strategy,
            temperature=temperature,
            k=k,
            p=p,
        )

        dur_val = float(raw_preds["dur_output"][0][0])
        vel_val = float(raw_preds["vel_output"][0][0])

        dur_val = np.clip(dur_val, 0.0, 1.0)
        vel_val = np.clip(vel_val, 0.0, 1.0)

        generated_pitches.append(pitch_idx)
        generated_durations.append(dur_val)
        generated_velocities.append(vel_val)

    return (
        np.array(generated_pitches[seq_length:], dtype=np.int32),
        np.array(generated_durations[seq_length:], dtype=np.float32),
        np.array(generated_velocities[seq_length:], dtype=np.float32),
    )


class MusicGenerator:
    def __init__(self):
        self.models = {}

    def load_model(self, style="classical"):
        model_path = config.MODELS_DIR / f"trained_model_{style}.keras"
        if not model_path.exists():
            model_path = config.MODELS_DIR / f"trained_model_{style}_final.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found for {style} at {model_path}")

        music_model = MusicLSTM()
        music_model.load(str(model_path))
        self.models[style] = music_model
        return music_model

    def get_model(self, style="classical"):
        if style not in self.models:
            return self.load_model(style)
        return self.models[style]

    def generate(self, style="classical", length=None, temperature=None,
                 strategy="temperature", seed_sequence=None, k=None, p=None):
        model = self.get_model(style)

        if temperature is None:
            temperature = config.TEMPERATURE
        if length is None:
            length = config.GENERATION_LENGTH
        if k is None:
            k = config.TOP_K
        if p is None:
            p = config.TOP_P

        return generate_music(
            model=model,
            seed_sequence=seed_sequence,
            length=length,
            temperature=temperature,
            strategy=strategy,
            k=k,
            p=p,
            style=style,
        )


def load_music_generator():
    generator = MusicGenerator()
    for style in config.N_STYLES:
        try:
            generator.load_model(style)
            print(f"Loaded model for {style}")
        except FileNotFoundError:
            print(f"Model for {style} not found, will need training")
    return generator
