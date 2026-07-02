import os
import glob
import json
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from music21 import converter, note, chord, stream, instrument, tempo as m21_tempo
from collections import Counter

from src.config import config


def load_midi_files(directory=None):
    if directory is None:
        directory = config.RAW_MIDI_DIR
    directory = str(directory)
    midi_files = []
    for ext in ("*.mid", "*.midi", "*.MID", "*.MIDI"):
        midi_files.extend(glob.glob(os.path.join(directory, "**", ext), recursive=True))
    return sorted(midi_files)


def parse_midi(filepath):
    try:
        score = converter.parse(filepath)
        return score
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
        return None


def extract_notes_from_stream(stream_obj):
    notes = []
    durations = []
    velocities = []
    offsets = []

    parts = stream_obj.parts if hasattr(stream_obj, 'parts') else [stream_obj]

    for part in parts:
        for element in part.flatten().notesAndRests:
            if isinstance(element, note.Note):
                notes.append(element.pitch.midi)
                durations.append(float(element.duration.quarterLength))
                velocities.append(element.volume.velocity if element.volume else 64)
                offsets.append(float(element.offset))
            elif isinstance(element, chord.Chord):
                root_note = element.sortAscending().pitches[0].midi
                notes.append(root_note)
                durations.append(float(element.duration.quarterLength))
                velocities.append(element.volume.velocity if element.volume else 64)
                offsets.append(float(element.offset))

    return np.array(notes), np.array(durations), np.array(velocities), np.array(offsets)


def normalize_sequences(notes, durations, velocities):
    notes = np.clip(notes, 0, 127).astype(int)
    durations = np.clip(durations, 0.125, 16.0)
    durations_log = np.log1p(durations)
    durations_norm = durations_log / np.log1p(16.0)
    velocities = np.clip(velocities, 0, 127).astype(np.float32) / 127.0
    return notes, durations_norm, velocities


def create_training_sequences(notes, durations, velocities, seq_length=None):
    if seq_length is None:
        seq_length = config.SEQUENCE_LENGTH

    n_sequences = max(1, len(notes) - seq_length)
    X_pitch, X_dur, X_vel = [], [], []
    y_pitch, y_dur, y_vel = [], [], []

    for i in range(n_sequences):
        X_pitch.append(notes[i : i + seq_length])
        X_dur.append(durations[i : i + seq_length])
        X_vel.append(velocities[i : i + seq_length])

        y_pitch.append(notes[i + seq_length])
        y_dur.append(durations[i + seq_length])
        y_vel.append(velocities[i + seq_length])

    X_pitch = np.array(X_pitch, dtype=np.int32)
    X_dur = np.array(X_dur, dtype=np.float32)
    X_vel = np.array(X_vel, dtype=np.float32)
    y_pitch = np.array(y_pitch, dtype=np.int32)
    y_dur = np.array(y_dur, dtype=np.float32)
    y_vel = np.array(y_vel, dtype=np.float32)

    return (X_pitch, X_dur, X_vel), (y_pitch, y_dur, y_vel)


def process_midi_file(filepath, seq_length=None):
    score = parse_midi(filepath)
    if score is None:
        return None

    notes, durations, velocities, _ = extract_notes_from_stream(score)
    if len(notes) < seq_length + 1:
        return None

    notes, durations, velocities = normalize_sequences(notes, durations, velocities)
    X, y = create_training_sequences(notes, durations, velocities, seq_length)
    return X, y


def process_all_midi_files(file_list=None, seq_length=None):
    if file_list is None:
        file_list = load_midi_files()

    if seq_length is None:
        seq_length = config.SEQUENCE_LENGTH

    all_X = {"pitch": [], "dur": [], "vel": []}
    all_y = {"pitch": [], "dur": [], "vel": []}
    stats = {
        "total_files": 0,
        "processed_files": 0,
        "skipped_files": 0,
        "total_sequences": 0,
        "total_notes": 0,
    }

    for fpath in tqdm(file_list, desc="Processing MIDI files"):
        stats["total_files"] += 1
        result = process_midi_file(fpath, seq_length)
        if result is None:
            stats["skipped_files"] += 1
            continue

        X, y = result
        all_X["pitch"].append(X[0])
        all_X["dur"].append(X[1])
        all_X["vel"].append(X[2])
        all_y["pitch"].append(y[0])
        all_y["dur"].append(y[1])
        all_y["vel"].append(y[2])

        stats["processed_files"] += 1
        stats["total_sequences"] += len(X[0])
        stats["total_notes"] += len(X[0]) * seq_length

    data = {
        "X_pitch": np.concatenate(all_X["pitch"]) if all_X["pitch"] else np.array([]),
        "X_dur": np.concatenate(all_X["dur"]) if all_X["dur"] else np.array([]),
        "X_vel": np.concatenate(all_X["vel"]) if all_X["vel"] else np.array([]),
        "y_pitch": np.concatenate(all_y["pitch"]) if all_y["pitch"] else np.array([]),
        "y_dur": np.concatenate(all_y["dur"]) if all_y["dur"] else np.array([]),
        "y_vel": np.concatenate(all_y["vel"]) if all_y["vel"] else np.array([]),
    }

    return data, stats


def save_processed_data(data, stats, prefix="music_data"):
    np.save(config.PROCESSED_DIR / f"{prefix}_X_pitch.npy", data["X_pitch"])
    np.save(config.PROCESSED_DIR / f"{prefix}_X_dur.npy", data["X_dur"])
    np.save(config.PROCESSED_DIR / f"{prefix}_X_vel.npy", data["X_vel"])
    np.save(config.PROCESSED_DIR / f"{prefix}_y_pitch.npy", data["y_pitch"])
    np.save(config.PROCESSED_DIR / f"{prefix}_y_dur.npy", data["y_dur"])
    np.save(config.PROCESSED_DIR / f"{prefix}_y_vel.npy", data["y_vel"])

    with open(config.PROCESSED_DIR / f"{prefix}_metadata.json", "w") as f:
        json.dump({
            "stats": {k: int(v) if isinstance(v, np.integer) else v for k, v in stats.items()},
            "config": {
                "seq_length": config.SEQUENCE_LENGTH,
                "vocab_size": config.VOCAB_SIZE,
            },
        }, f, indent=2)

    print(f"Saved processed data to {config.PROCESSED_DIR}")
    return config.PROCESSED_DIR / f"{prefix}_metadata.json"


def load_processed_data(prefix="music_data"):
    data = {
        "X_pitch": np.load(config.PROCESSED_DIR / f"{prefix}_X_pitch.npy"),
        "X_dur": np.load(config.PROCESSED_DIR / f"{prefix}_X_dur.npy"),
        "X_vel": np.load(config.PROCESSED_DIR / f"{prefix}_X_vel.npy"),
        "y_pitch": np.load(config.PROCESSED_DIR / f"{prefix}_y_pitch.npy"),
        "y_dur": np.load(config.PROCESSED_DIR / f"{prefix}_y_dur.npy"),
        "y_vel": np.load(config.PROCESSED_DIR / f"{prefix}_y_vel.npy"),
    }

    metadata_path = config.PROCESSED_DIR / f"{prefix}_metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
    else:
        metadata = {}

    return data, metadata


def generate_synthetic_midi(style="classical", num_files=None):
    if num_files is None:
        num_files = config.SYNTHETIC_NUM_FILES

    saved_files = []
    for i in tqdm(range(num_files), desc=f"Generating {style} MIDI files"):
        score = _create_synthetic_piece(style)
        filename = config.RAW_MIDI_DIR / f"synthetic_{style}_{i:04d}.mid"
        score.write("midi", fp=str(filename))
        saved_files.append(str(filename))

    return saved_files


def _create_synthetic_piece(style="classical"):
    s = stream.Score()
    p = stream.Part()
    p.append(instrument.Piano())

    if style == "classical":
        p.append(m21_tempo.MetronomeMark(number=120))
        scales = [
            [60, 62, 64, 65, 67, 69, 71, 72],
            [67, 69, 71, 72, 74, 76, 77, 79],
            [55, 57, 59, 60, 62, 64, 65, 67],
        ]
        note_count = random.randint(*config.SYNTHETIC_NOTES_PER_FILE)
        for _ in range(note_count):
            scale = random.choice(scales)
            pitch = random.choice(scale + [scale[0] - 12])
            dur = random.choice([0.25, 0.5, 0.5, 1.0, 1.0, 1.0, 2.0])
            vel = random.randint(60, 100)
            n = note.Note(pitch, quarterLength=dur)
            n.volume.velocity = vel
            p.append(n)

    elif style == "jazz":
        p.append(m21_tempo.MetronomeMark(number=140))
        blues_scale = [60, 63, 65, 66, 67, 70, 72]
        dom7_arpeggios = [[67, 71, 74, 77], [65, 69, 72, 75], [62, 66, 69, 72]]
        note_count = random.randint(*config.SYNTHETIC_NOTES_PER_FILE)
        for _ in range(note_count):
            if random.random() < 0.4:
                pitches = random.choice(dom7_arpeggios)
                for pch in pitches:
                    n = note.Note(pch, quarterLength=0.25)
                    n.volume.velocity = random.randint(70, 110)
                    p.append(n)
            else:
                pitch = random.choice(blues_scale + [b + 12 for b in blues_scale])
                dur = random.choice([0.25, 0.5, 0.5, 1.0, 1.5])
                vel = random.randint(60, 110)
                n = note.Note(pitch, quarterLength=dur)
                n.volume.velocity = vel
                p.append(n)

    elif style == "pop":
        p.append(m21_tempo.MetronomeMark(number=100))
        pop_chords = [
            [60, 64, 67],
            [62, 65, 69],
            [55, 59, 62],
            [57, 60, 64],
            [65, 69, 72],
            [67, 71, 74],
        ]
        melody_notes = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79]
        note_count = random.randint(*config.SYNTHETIC_NOTES_PER_FILE)
        beat = 0
        for _ in range(note_count // 4):
            chord_notes = random.choice(pop_chords)
            for c in chord_notes:
                ch = chord.Chord([c, c + 12])
                ch.quarterLength = 2.0
                ch.volume.velocity = random.randint(50, 80)
                p.append(ch)
                beat += 2
            for _ in range(random.randint(2, 4)):
                pitch = random.choice(melody_notes)
                dur = random.choice([0.25, 0.5, 0.5, 1.0])
                vel = random.randint(70, 100)
                n = note.Note(pitch, quarterLength=dur)
                n.volume.velocity = vel
                p.append(n)

    s.append(p)
    return s


def get_dataset_statistics(data, save_report=True):
    pitch_counts = Counter(data["y_pitch"].tolist())
    unique_pitches = len(pitch_counts)

    pitch_array = data["y_pitch"]
    dur_array = data["y_dur"]
    vel_array = data["y_vel"]

    stats = {
        "total_sequences": len(pitch_array),
        "unique_pitches": unique_pitches,
        "pitch_mean": float(np.mean(pitch_array)),
        "pitch_std": float(np.std(pitch_array)),
        "pitch_min": int(np.min(pitch_array)),
        "pitch_max": int(np.max(pitch_array)),
        "duration_mean": float(np.mean(dur_array)),
        "duration_std": float(np.std(dur_array)),
        "velocity_mean": float(np.mean(vel_array)),
        "velocity_std": float(np.std(vel_array)),
        "most_common_pitches": pitch_counts.most_common(10),
    }

    if save_report:
        df = pd.DataFrame({
            "pitch": pitch_array,
            "duration": dur_array,
            "velocity": vel_array,
        })
        report_path = config.PROCESSED_DIR / "dataset_statistics.csv"
        df.describe().to_csv(report_path)
        stats["report_path"] = str(report_path)

    return stats
