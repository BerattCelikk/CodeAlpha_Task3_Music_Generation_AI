import os
import io
import base64
import random
import numpy as np
from music21 import stream, note, chord, tempo, meter, dynamics, instrument, midi

from src.config import config


def denormalize_duration(norm_dur):
    return np.expm1(norm_dur * np.log1p(16.0))


def sequence_to_music21(pitches, durations, velocities, bpm=None):
    if bpm is None:
        bpm = config.DEFAULT_BPM

    s = stream.Score()
    p = stream.Part()

    p.append(instrument.Piano())
    p.append(tempo.MetronomeMark(number=bpm))
    p.append(meter.TimeSignature(f"{config.DEFAULT_TIME_SIGNATURE[0]}/{config.DEFAULT_TIME_SIGNATURE[1]}"))

    for i in range(len(pitches)):
        midi_pitch = int(pitches[i])
        midi_pitch = np.clip(midi_pitch, 0, 127)

        quarter_length = denormalize_duration(durations[i])
        quarter_length = max(0.125, min(8.0, quarter_length))

        velocity = int(velocities[i] * 127)
        velocity = np.clip(velocity, 0, 127)

        n = note.Note(midi_pitch, quarterLength=quarter_length)
        n.volume.velocity = velocity
        n.storedInstrument = instrument.Piano()

        p.append(n)

    s.append(p)
    return s


def save_midi(pitches, durations, velocities, filepath, bpm=None):
    if bpm is None:
        bpm = config.DEFAULT_BPM

    s = sequence_to_music21(pitches, durations, velocities, bpm)
    s.write("midi", fp=str(filepath))
    return filepath


def save_midi_bytes(pitches, durations, velocities, bpm=None):
    if bpm is None:
        bpm = config.DEFAULT_BPM

    s = sequence_to_music21(pitches, durations, velocities, bpm)
    temp_path = config.GENERATED_MUSIC_DIR / "_temp_output.mid"
    s.write("midi", fp=str(temp_path))
    with open(temp_path, "rb") as f:
        midi_bytes = f.read()
    temp_path.unlink(missing_ok=True)
    return midi_bytes


def get_midi_base64(pitches, durations, velocities, bpm=None):
    midi_bytes = save_midi_bytes(pitches, durations, velocities, bpm)
    return base64.b64encode(midi_bytes).decode("utf-8")


def get_midi_audio_tag(pitches, durations, velocities, bpm=None):
    b64 = get_midi_base64(pitches, durations, velocities, bpm)
    return f'<audio controls src="data:audio/midi;base64,{b64}"></audio>'


def get_piano_roll_matrix(pitches, durations, velocities, max_notes=None):
    if max_notes is not None:
        pitches = pitches[:max_notes]
        durations = durations[:max_notes]
        velocities = velocities[:max_notes]

    total_time = int(np.sum(denormalize_duration(durations) * 4))
    piano_roll = np.zeros((128, max(1, total_time)), dtype=np.float32)
    current_time = 0

    for i in range(len(pitches)):
        pitch = int(pitches[i])
        dur = denormalize_duration(durations[i])
        vel = velocities[i]
        time_steps = max(1, int(dur * 4))

        if pitch < 128:
            end = min(current_time + time_steps, piano_roll.shape[1])
            piano_roll[pitch, current_time:end] = vel

        current_time += time_steps
        if current_time >= piano_roll.shape[1]:
            break

    return piano_roll


def validate_midi_sequence(pitches, durations, velocities):
    valid_pitches = all(0 <= p <= 127 for p in pitches)
    valid_durations = all(0 < d <= 1.0 for d in durations)
    valid_velocities = all(0 <= v <= 1.0 for v in velocities)
    return valid_pitches and valid_durations and valid_velocities


def apply_dynamics(pitches, durations, velocities):
    velocities_out = velocities.copy()
    window = 16
    for i in range(len(velocities_out)):
        start = max(0, i - window // 2)
        end = min(len(velocities_out), i + window // 2)
        local_mean = np.mean(velocities_out[start:end])
        velocities_out[i] = 0.7 * velocities_out[i] + 0.3 * local_mean
    return pitches, durations, velocities_out


def smooth_transitions(pitches, durations, velocities):
    pitches_out = pitches.copy()
    for i in range(1, len(pitches_out) - 1):
        if abs(int(pitches_out[i]) - int(pitches_out[i - 1])) > 12:
            if random.random() < 0.3:
                mid = (int(pitches_out[i]) + int(pitches_out[i - 1])) // 2
                pitches_out[i] = mid
    return pitches_out, durations, velocities


def get_note_name(midi_pitch):
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    octave = (midi_pitch // 12) - 1
    note_idx = midi_pitch % 12
    return f"{names[note_idx]}{octave}"
