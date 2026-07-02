import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from collections import Counter

from src.config import config
from src.midi_utils import denormalize_duration, get_note_name


def set_style():
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12


def plot_piano_roll(pitches, durations, velocities, title="Piano Roll", max_notes=200):
    set_style()
    fig, ax = plt.subplots(figsize=(14, 8))

    pitches = pitches[:max_notes]
    durations = durations[:max_notes]
    velocities = velocities[:max_notes]

    note_colors = plt.cm.viridis(velocities)

    current_time = 0
    for i in range(len(pitches)):
        pitch = int(pitches[i])
        dur = denormalize_duration(durations[i])
        vel = velocities[i] if velocities is not None else 0.7

        rect = Rectangle(
            (current_time, pitch - 0.4), dur, 0.8,
            facecolor=plt.cm.plasma(vel),
            edgecolor="black",
            linewidth=0.3,
            alpha=0.9,
        )
        ax.add_patch(rect)
        current_time += dur

    ax.set_xlim(0, current_time)
    ax.set_ylim(20, 110)
    ax.set_xlabel("Time (quarter notes)")
    ax.set_ylabel("MIDI Pitch")
    ax.set_title(title, fontsize=14, fontweight="bold")

    tick_interval = max(1, int(current_time / 20))
    ax.set_xticks(np.arange(0, current_time + 1, tick_interval))

    note_names = [60, 64, 67, 72, 76, 79, 84]
    note_labels = [get_note_name(n) for n in note_names]
    ax.set_yticks(note_names)
    ax.set_yticklabels(note_labels)

    sm = plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label="Velocity", shrink=0.8)
    cbar.ax.yaxis.label.set_size(10)

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_pitch_distribution(pitches, title="Pitch Distribution"):
    set_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    pitch_counts = Counter(pitches)
    pitches_range = np.arange(0, 128)
    counts = [pitch_counts.get(p, 0) for p in pitches_range]

    bars = ax.bar(pitches_range, counts, color="#2E86AB",
                  edgecolor="none", alpha=0.8)

    ax.set_xlabel("MIDI Pitch")
    ax.set_ylabel("Frequency")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(-1, 128)

    important_notes = [60, 64, 67, 72, 76, 79, 84]
    for n in important_notes:
        ax.axvline(x=n, color="red", linestyle="--", alpha=0.3, linewidth=0.5)

    note_labels = {60: "C4", 64: "E4", 67: "G4", 72: "C5", 76: "E5", 79: "G5", 84: "C6"}
    for n, label in note_labels.items():
        ax.text(n, max(counts) * 0.95 if max(counts) > 0 else 1, label,
                ha="center", fontsize=8, rotation=45)

    fig.tight_layout()
    return fig


def plot_duration_distribution(durations, title="Note Duration Distribution"):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    actual_durations = denormalize_duration(np.array(durations))

    bins = [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    labels = ["1/8", "1/4", "1/2", "3/4", "1", "1.5", "2", "3", "4", "6", "8"]

    counts, _, patches = ax.hist(actual_durations, bins=bins, edgecolor="white",
                                 color="#2E86AB", alpha=0.85, rwidth=0.9)

    ax.set_xlabel("Duration (quarter notes)")
    ax.set_ylabel("Frequency")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(bins)
    ax.set_xticklabels(labels, rotation=45)

    for i, (count, patch) in enumerate(zip(counts, patches)):
        if count > 0:
            ax.text(patch.get_x() + patch.get_width() / 2, count + max(counts) * 0.01,
                    f"{int(count)}", ha="center", fontsize=8)

    fig.tight_layout()
    return fig


def plot_velocity_distribution(velocities, title="Velocity Distribution"):
    set_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    actual_velocities = (np.array(velocities) * 127).astype(int)

    ax.hist(actual_velocities, bins=16, edgecolor="white",
            color="#A23B72", alpha=0.85, rwidth=0.9)

    ax.set_xlabel("Velocity (MIDI)")
    ax.set_ylabel("Frequency")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, 127)

    fig.tight_layout()
    return fig


def plot_training_history(history):
    set_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    axes[0, 0].plot(history.history.get("loss", []), label="Train Loss", color="#2E86AB")
    axes[0, 0].plot(history.history.get("val_loss", []), label="Val Loss", color="#A23B72")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    pitch_acc_key = "pitch_output_accuracy"
    val_pitch_acc_key = "val_pitch_output_accuracy"
    if pitch_acc_key in history.history:
        axes[0, 1].plot(history.history[pitch_acc_key], label="Train", color="#2E86AB")
        if val_pitch_acc_key in history.history:
            axes[0, 1].plot(history.history[val_pitch_acc_key], label="Val", color="#A23B72")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Accuracy")
        axes[0, 1].set_title("Pitch Accuracy")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

    dur_mae_key = "dur_output_mae"
    val_dur_mae_key = "val_dur_output_mae"
    if dur_mae_key in history.history:
        axes[0, 2].plot(history.history[dur_mae_key], label="Train", color="#2E86AB")
        if val_dur_mae_key in history.history:
            axes[0, 2].plot(history.history[val_dur_mae_key], label="Val", color="#A23B72")
        axes[0, 2].set_xlabel("Epoch")
        axes[0, 2].set_ylabel("MAE")
        axes[0, 2].set_title("Duration MAE")
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

    vel_mae_key = "vel_output_mae"
    val_vel_mae_key = "val_vel_output_mae"
    if vel_mae_key in history.history:
        axes[1, 0].plot(history.history[vel_mae_key], label="Train", color="#2E86AB")
        if val_vel_mae_key in history.history:
            axes[1, 0].plot(history.history[val_vel_mae_key], label="Val", color="#A23B72")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("MAE")
        axes[1, 0].set_title("Velocity MAE")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

    lr_key = "lr" if "lr" in history.history else "learning_rate"
    if lr_key in history.history:
        axes[1, 1].plot(history.history[lr_key], color="#F18F01")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Learning Rate")
        axes[1, 1].set_title("Learning Rate")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].axis("off")

    final_loss = history.history.get("loss", [None])[-1]
    final_acc = history.history.get(pitch_acc_key, [None])[-1]
    info_text = f"Final Loss: {final_loss:.4f}" if final_loss else ""
    info_text += f"\nFinal Pitch Acc: {final_acc:.4f}" if final_acc else ""
    if info_text:
        axes[1, 2].text(0.5, 0.5, info_text, ha="center", va="center",
                        transform=axes[1, 2].transAxes, fontsize=13,
                        bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.5))

    fig.suptitle("Training History", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_dataset_statistics(data):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    pitches = data["y_pitch"]
    durations = data["y_dur"]
    velocities = data["y_vel"]

    ax1 = axes[0, 0]
    pitch_counts = Counter(pitches)
    pitches_range = np.arange(0, 128)
    counts = [pitch_counts.get(p, 0) for p in pitches_range]
    ax1.bar(pitches_range, counts, color=plt.cm.viridis(np.linspace(0, 1, 128)),
            edgecolor="none", alpha=0.8)
    ax1.set_xlabel("MIDI Pitch")
    ax1.set_ylabel("Count")
    ax1.set_title("Pitch Distribution")
    ax1.set_xlim(-1, 128)

    ax2 = axes[0, 1]
    actual_durations = denormalize_duration(np.array(durations))
    ax2.hist(actual_durations, bins=30, color="#2E86AB", edgecolor="white", alpha=0.8)
    ax2.set_xlabel("Duration (quarter notes)")
    ax2.set_ylabel("Count")
    ax2.set_title("Duration Distribution")

    ax3 = axes[1, 0]
    actual_velocities = (np.array(velocities) * 127).astype(int)
    ax3.hist(actual_velocities, bins=20, color="#A23B72", edgecolor="white", alpha=0.8)
    ax3.set_xlabel("Velocity")
    ax3.set_ylabel("Count")
    ax3.set_title("Velocity Distribution")
    ax3.set_xlim(0, 127)

    ax4 = axes[1, 1]
    scatter = ax4.scatter(durations[:5000], velocities[:5000],
                          c=pitches[:5000], cmap="viridis", alpha=0.5, s=10)
    ax4.set_xlabel("Duration (normalized)")
    ax4.set_ylabel("Velocity (normalized)")
    ax4.set_title("Duration vs Velocity (colored by pitch)")
    plt.colorbar(scatter, ax=ax4, label="MIDI Pitch", shrink=0.8)

    fig.suptitle("Dataset Statistics", fontsize=16, fontweight="bold")
    fig.tight_layout()
    return fig


def save_all_visualizations(data, prefix="music_data"):
    figures = {
        "pitch_distribution": plot_pitch_distribution(data["y_pitch"]),
        "duration_distribution": plot_duration_distribution(data["y_dur"]),
        "velocity_distribution": plot_velocity_distribution(data["y_vel"]),
        "dataset_statistics": plot_dataset_statistics(data),
    }

    saved_paths = []
    for name, fig in figures.items():
        path = config.VISUALIZATIONS_DIR / f"{prefix}_{name}.png"
        fig.savefig(str(path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(path))
        print(f"Saved visualization: {path}")

    return saved_paths
