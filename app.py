import os
import sys
import json
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import config
from src.generate import MusicGenerator, create_seed_sequence
from src.midi_utils import (
    save_midi_bytes, save_midi, denormalize_duration, get_note_name
)
from src.visualization import (
    plot_piano_roll, plot_pitch_distribution, plot_duration_distribution,
    plot_training_history, plot_dataset_statistics, set_style
)


st.set_page_config(
    page_title="AI Music Generator",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "generator" not in st.session_state:
    st.session_state.generator = None
if "generated" not in st.session_state:
    st.session_state.generated = None
if "midi_bytes" not in st.session_state:
    st.session_state.midi_bytes = None


def load_generator():
    if st.session_state.generator is None:
        with st.spinner("Loading models..."):
            gen = MusicGenerator()
            loaded = 0
            for style in config.N_STYLES:
                try:
                    gen.load_model(style)
                    loaded += 1
                except FileNotFoundError:
                    pass
            st.session_state.generator = gen
            return gen, loaded
    return st.session_state.generator, len(config.N_STYLES)


def main():
    st.title("🎵 AI Music Generator")
    st.markdown("### Generate original music with deep learning LSTM neural networks")

    gen, n_loaded = load_generator()

    tab_gen, tab_explore, tab_insights, tab_about = st.tabs(
        ["🎹 Generate", "📊 Explore Models", "📈 Data Insights", "ℹ️ About"]
    )

    with st.sidebar:
        st.header("⚙️ Generation Settings")

        style = st.selectbox("Music Style", config.N_STYLES,
                             format_func=lambda x: x.capitalize())

        length = st.slider("Number of Notes", 100, 2000, 500, 50,
                           help="Total notes to generate")

        temperature = st.slider("Temperature (Creativity)", 0.3, 1.8, 0.7, 0.05,
                                help="Higher = more creative/random, Lower = more structured")

        strategy = st.radio(
            "Sampling Strategy",
            ["temperature", "greedy", "top_k", "top_p"],
            format_func=lambda x: {
                "temperature": "🌡️ Temperature Sampling",
                "greedy": "🎯 Greedy (always highest)",
                "top_k": "🔝 Top-K Sampling",
                "top_p": "🎲 Top-P (Nucleus) Sampling",
            }[x],
            index=0,
        )

        top_k = config.TOP_K
        top_p = config.TOP_P
        if strategy == "top_k":
            top_k = st.slider("K value", 2, 50, 10, 1)
        elif strategy == "top_p":
            top_p = st.slider("P value", 0.5, 1.0, 0.95, 0.01)

        bpm = st.slider("Tempo (BPM)", 60, 200, 120, 5)

        generate_btn = st.button("🎹 Generate Music", type="primary", use_container_width=True)

    with tab_gen:
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader("Generated Music")

            if generate_btn:
                with st.spinner(f"🎼 Generating {style} music..."):
                    progress_bar = st.progress(0, text="Generating...")

                    seed = create_seed_sequence(style)
                    progress_bar.progress(0.1, text="Seed sequence created")

                    try:
                        pitches, durations, velocities = gen.generate(
                            style=style,
                            length=length,
                            temperature=temperature,
                            strategy=strategy,
                            seed_sequence=seed,
                            k=top_k,
                            p=top_p,
                        )
                        progress_bar.progress(0.7, text="Music generated, converting to MIDI...")

                        st.session_state.generated = (pitches, durations, velocities)

                        midi_bytes = save_midi_bytes(pitches, durations, velocities, bpm=bpm)
                        st.session_state.midi_bytes = midi_bytes

                        progress_bar.progress(1.0, text="Done!")
                        st.success(f"✨ Generated {len(pitches)} notes of {style} music!")

                    except FileNotFoundError as e:
                        st.error(f"Model not found: {e}")
                        st.info("Please train the model first by running: python -m src.train")
                        st.session_state.generated = None
                        st.session_state.midi_bytes = None

            if st.session_state.midi_bytes is not None:
                st.audio(st.session_state.midi_bytes, format="audio/midi")

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button(
                        "💾 Download MIDI",
                        st.session_state.midi_bytes,
                        file_name=f"generated_{style}_{length}notes.mid",
                        mime="audio/midi",
                        use_container_width=True,
                    )
                with col_dl2:
                    midi_path = config.GENERATED_MUSIC_DIR / f"generated_{style}_{length}notes.mid"
                    pits, durs, vels = st.session_state.generated
                    save_midi(pits, durs, vels, str(midi_path), bpm=bpm)
                    st.success(f"Saved to {midi_path.name}")

                st.divider()

                pitches, durations, velocities = st.session_state.generated
                note_durs = denormalize_duration(np.array(durations))
                total_time = np.sum(note_durs)
                avg_dur = np.mean(note_durs)
                pitch_range = int(np.max(pitches)) - int(np.min(pitches))

                metrics_cols = st.columns(5)
                with metrics_cols[0]:
                    st.metric("Total Notes", f"{len(pitches):,}")
                with metrics_cols[1]:
                    st.metric("Duration", f"{total_time:.1f} beats")
                with metrics_cols[2]:
                    st.metric("Avg Note Length", f"{avg_dur:.2f}")
                with metrics_cols[3]:
                    st.metric("Pitch Range", f"{pitch_range}")
                with metrics_cols[4]:
                    st.metric("Unique Pitches", f"{len(set(pitches.tolist()))}")

                st.subheader("🎼 Piano Roll Visualization")
                fig = plot_piano_roll(pitches, durations, velocities,
                                      title=f"{style.capitalize()} Music - Piano Roll",
                                      max_notes=min(200, len(pitches)))
                st.pyplot(fig)
                plt.close(fig)

        with col_right:
            st.subheader("🎹 Note Preview")

            if st.session_state.generated is not None:
                pitches, durations, velocities = st.session_state.generated
                preview_len = min(30, len(pitches))
                note_data = []
                for i in range(preview_len):
                    name = get_note_name(int(pitches[i]))
                    dur = denormalize_duration(durations[i])
                    vel = int(velocities[i] * 127)
                    note_data.append({
                        "#": i + 1,
                        "Note": name,
                        "Pitch": int(pitches[i]),
                        "Dur": f"{dur:.2f}",
                        "Vel": vel,
                    })

                st.dataframe(note_data, use_container_width=True, hide_index=True)

                st.divider()
                st.subheader("📊 Quick Stats")
                if len(pitches) > 0:
                    hist_fig = plot_pitch_distribution(pitches, title=f"{style.capitalize()} Pitch Distribution")
                    st.pyplot(hist_fig)
                    plt.close(hist_fig)

            else:
                st.info("Generate some music to see the note preview!")

    with tab_explore:
        st.subheader("📊 Trained Models")

        model_files = list(config.MODELS_DIR.glob("trained_model_*.keras"))
        if model_files:
            for mf in model_files:
                style_name = mf.stem.replace("trained_model_", "").replace("_final", "").replace("_", " ").title()
                meta_path = mf.with_name(mf.stem.replace("trained_model_", "trained_model_").replace("_final", "") + "_metadata.json")
                meta_path2 = mf.with_name(mf.stem + "_metadata.json")
                size_mb = os.path.getsize(mf) / (1024 * 1024)

                with st.expander(f"🎵 {style_name} - {mf.name}"):
                    st.write(f"**File:** `{mf.name}`")
                    st.write(f"**Size:** {size_mb:.2f} MB")
                    st.write(f"**Path:** {mf}")

                    meta = None
                    if meta_path2.exists():
                        with open(meta_path2) as f:
                            meta = json.load(f)
                    elif meta_path.exists():
                        with open(meta_path) as f:
                            meta = json.load(f)

                    if meta:
                        st.json(meta)

                    hist_path = mf.parent / "training_history.json"
                    if hist_path.exists():
                        with open(hist_path) as f:
                            hist = json.load(f)
                        dummy_history = type('obj', (object,), {'history': hist})()
                        try:
                            fig = plot_training_history(dummy_history)
                            st.pyplot(fig)
                            plt.close(fig)
                        except Exception:
                            st.info("Training history plot unavailable")
        else:
            st.warning("No trained models found. Train models first:")
            st.code("python -m src.train --style all --epochs 50")
            if st.button("Train Models Now"):
                with st.spinner("Training models (this may take a while)..."):
                    from src.train import train_all_styles
                    train_all_styles()
                st.rerun()

    with tab_insights:
        st.subheader("📈 Data Insights")

        processed_files = list(config.PROCESSED_DIR.glob("*_metadata.json"))
        if processed_files:
            selected_meta = st.selectbox(
                "Select dataset",
                processed_files,
                format_func=lambda x: x.stem.replace("_metadata", "").replace("music_data_", "").title(),
            )

            if selected_meta:
                with open(selected_meta) as f:
                    meta = json.load(f)
                st.json(meta)

                prefix = selected_meta.stem.replace("_metadata", "")
                try:
                    from src.data_loader import load_processed_data
                    data, _ = load_processed_data(prefix)
                    if data["y_pitch"].size > 0:
                        st.write(f"**Loaded {data['y_pitch'].shape[0]:,} sequences**")

                        fig = plot_dataset_statistics(data)
                        st.pyplot(fig)
                        plt.close(fig)
                except Exception as e:
                    st.error(f"Could not load data: {e}")
        else:
            st.info("No processed data found. Generate data first.")

        vis_files = list(config.VISUALIZATIONS_DIR.glob("*.png"))
        if vis_files:
            st.subheader("Saved Visualizations")
            cols = st.columns(3)
            for i, vf in enumerate(vis_files):
                with cols[i % 3]:
                    st.image(str(vf), caption=vf.stem, use_container_width=True)

    with tab_about:
        st.subheader("ℹ️ About AI Music Generator")

        st.markdown("""
        ## How It Works

        This AI Music Generator uses **deep learning with LSTM (Long Short-Term Memory)** neural networks
        to learn musical patterns and generate original compositions.

        ### Architecture

        - **Input Layer**: Sequence of 50 notes (pitch, duration, velocity)
        - **Embedding Layer**: Converts note indices to 128-dimensional vectors
        - **LSTM Layers**: 2 stacked layers with 256 units each
        - **Dropout**: 30% dropout for regularization
        - **Output Layers**:
          - Pitch: 128 classes (softmax) - which note to play
          - Duration: Regression (sigmoid) - how long to hold note
          - Velocity: Regression (sigmoid) - how hard to strike

        ### Sampling Strategies

        | Strategy | Description |
        |---|---|
        | **Greedy** | Always picks the highest probability note |
        | **Temperature** | Adjusts randomness of the probability distribution |
        | **Top-K** | Samples only from the K most likely notes |
        | **Top-P (Nucleus)** | Samples from smallest set with cumulative probability ≥ P |

        ### Data

        The system generates synthetic training data in three styles:
        - **Classical**: Scale-based melodies with varied durations
        - **Jazz**: Blues scales with swing rhythms and chord arpeggios
        - **Pop**: Chord progressions with melodic patterns

        For production use, replace synthetic data with real MIDI files in `data/raw/midi_files/`.

        ### Technologies Used

        - **TensorFlow/Keras** - Deep learning framework
        - **music21** - MIDI processing and music theory toolkit
        - **Streamlit** - Interactive web interface
        - **Matplotlib** - Visualization
        - **NumPy/Pandas** - Data manipulation

        ### Usage

        1. **Train models**: `python -m src.train --style all --epochs 50`
        2. **Run app**: `streamlit run app.py`
        3. **Generate**: Select style, adjust settings, and generate!
        """)

    st.sidebar.divider()
    st.sidebar.markdown("### Model Status")

    for style in config.N_STYLES:
        model_path = config.MODELS_DIR / f"trained_model_{style}.keras"
        final_path = config.MODELS_DIR / f"trained_model_{style}_final.keras"
        if model_path.exists() or final_path.exists():
            st.sidebar.success(f"✅ {style.capitalize()}: Trained")
        else:
            st.sidebar.warning(f"⚠️ {style.capitalize()}: Not trained")

    st.sidebar.divider()
    st.sidebar.markdown("### Quick Actions")
    if st.sidebar.button("🔄 Retrain All Models"):
        with st.spinner("Training all models..."):
            from src.train import train_all_styles
            train_all_styles()
        st.sidebar.success("Training complete!")
        st.rerun()


if __name__ == "__main__":
    main()
