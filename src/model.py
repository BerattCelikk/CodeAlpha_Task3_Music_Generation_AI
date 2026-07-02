import os
import json
import numpy as np
import keras
from keras import layers, models, callbacks, optimizers, losses

from src.config import config


class MusicLSTM:
    def __init__(self, vocab_size=None, seq_length=None, embedding_dim=None,
                 lstm_units=None, num_lstm_layers=None, dropout_rate=None,
                 learning_rate=None):
        self.vocab_size = vocab_size or config.VOCAB_SIZE
        self.seq_length = seq_length or config.SEQUENCE_LENGTH
        self.embedding_dim = embedding_dim or config.EMBEDDING_DIM
        self.lstm_units = lstm_units or config.LSTM_UNITS
        self.num_lstm_layers = num_lstm_layers or config.NUM_LSTM_LAYERS
        self.dropout_rate = dropout_rate or config.DROPOUT_RATE
        self.learning_rate = learning_rate or config.LEARNING_RATE
        self.model = None
        self.history = None

    def build(self):
        pitch_input = layers.Input(shape=(self.seq_length,), name="pitch_input", dtype="int32")
        dur_input = layers.Input(shape=(self.seq_length,), name="dur_input")
        vel_input = layers.Input(shape=(self.seq_length,), name="vel_input")

        pitch_embed = layers.Embedding(
            input_dim=self.vocab_size,
            output_dim=self.embedding_dim,
            name="pitch_embedding"
        )(pitch_input)

        pitch_embed = layers.Reshape((self.seq_length, self.embedding_dim))(pitch_embed)

        dur_expanded = layers.Reshape((self.seq_length, 1))(dur_input)
        vel_expanded = layers.Reshape((self.seq_length, 1))(vel_input)

        combined = layers.Concatenate(axis=-1, name="feature_concat")(
            [pitch_embed, dur_expanded, vel_expanded]
        )

        x = combined
        for i in range(self.num_lstm_layers):
            return_seq = i < self.num_lstm_layers - 1
            x = layers.LSTM(
                self.lstm_units,
                return_sequences=return_seq,
                name=f"lstm_{i+1}"
            )(x)
            x = layers.Dropout(self.dropout_rate, name=f"dropout_{i+1}")(x)

        pitch_out = layers.Dense(256, activation="relu", name="pitch_hidden")(x)
        pitch_out = layers.Dropout(self.dropout_rate, name="pitch_dropout")(pitch_out)
        pitch_out = layers.Dense(self.vocab_size, activation="softmax", name="pitch_output")(pitch_out)

        dur_out = layers.Dense(64, activation="relu", name="dur_hidden")(x)
        dur_out = layers.Dense(1, activation="sigmoid", name="dur_output")(dur_out)

        vel_out = layers.Dense(64, activation="relu", name="vel_hidden")(x)
        vel_out = layers.Dense(1, activation="sigmoid", name="vel_output")(vel_out)

        self.model = models.Model(
            inputs={"pitch_input": pitch_input, "dur_input": dur_input, "vel_input": vel_input},
            outputs={"pitch_output": pitch_out, "dur_output": dur_out, "vel_output": vel_out},
            name="MusicLSTM"
        )

        self._compile()
        return self.model

    def _compile(self):
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss={
                "pitch_output": losses.SparseCategoricalCrossentropy(),
                "dur_output": "mse",
                "vel_output": "mse",
            },
            loss_weights={
                "pitch_output": 1.0,
                "dur_output": 0.2,
                "vel_output": 0.1,
            },
            metrics={
                "pitch_output": ["accuracy"],
                "dur_output": ["mae"],
                "vel_output": ["mae"],
            }
        )

    def summary(self):
        if self.model is None:
            self.build()
        self.model.summary()

    def get_callbacks(self, model_path=None):
        if model_path is None:
            model_path = config.MODELS_DIR / "best_model.keras"

        cb_list = [
            callbacks.ModelCheckpoint(
                str(model_path),
                monitor="loss",
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            ),
            callbacks.EarlyStopping(
                monitor="loss",
                patience=10,
                restore_best_weights=True,
                verbose=1,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1,
            ),
        ]
        return cb_list

    def train(self, X, y, epochs=None, batch_size=None, validation_split=None,
              callbacks_list=None, model_path=None):
        if self.model is None:
            self.build()

        epochs = epochs or config.EPOCHS
        batch_size = batch_size or config.BATCH_SIZE
        validation_split = validation_split or config.VALIDATION_SPLIT

        if callbacks_list is None:
            callbacks_list = self.get_callbacks(model_path)

        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks_list,
            verbose=1,
        )
        return self.history

    def save(self, filepath=None):
        if self.model is None:
            raise ValueError("No model to save. Build or load a model first.")

        if filepath is None:
            filepath = config.MODELS_DIR / "trained_model.keras"

        self.model.save(str(filepath))
        print(f"Model saved to {filepath}")

        json_path = filepath.with_name(filepath.stem + "_architecture.json")
        model_json = self.model.to_json()
        with open(json_path, "w") as f:
            f.write(model_json)

        metadata = {
            "vocab_size": self.vocab_size,
            "seq_length": self.seq_length,
            "embedding_dim": self.embedding_dim,
            "lstm_units": self.lstm_units,
            "num_lstm_layers": self.num_lstm_layers,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
        }
        meta_path = filepath.with_name(filepath.stem + "_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        if self.history:
            hist_path = filepath.with_name("training_history.json")
            hist_dict = {
                k: [float(v) for v in vals]
                for k, vals in self.history.history.items()
            }
            with open(hist_path, "w") as f:
                json.dump(hist_dict, f, indent=2)

    def load(self, filepath):
        filepath = str(filepath)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        self.model = models.load_model(filepath)

        meta_path = filepath.rsplit(".", 1)[0] + "_metadata.json"
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                metadata = json.load(f)
            self.vocab_size = metadata.get("vocab_size", self.vocab_size)
            self.seq_length = metadata.get("seq_length", self.seq_length)
            self.embedding_dim = metadata.get("embedding_dim", self.embedding_dim)
            self.lstm_units = metadata.get("lstm_units", self.lstm_units)
            self.num_lstm_layers = metadata.get("num_lstm_layers", self.num_lstm_layers)
            self.dropout_rate = metadata.get("dropout_rate", self.dropout_rate)
            self.learning_rate = metadata.get("learning_rate", self.learning_rate)

        print(f"Model loaded from {filepath}")
        return self.model

    def predict(self, X, temperature=1.0):
        if self.model is None:
            raise ValueError("No model loaded.")

        raw_preds = self.model.predict(X, verbose=0)
        pitch_logits = raw_preds["pitch_output"][0]

        if temperature != 1.0:
            pitch_logits = np.log(pitch_logits + 1e-10) / temperature
            pitch_logits = np.exp(pitch_logits) / np.sum(np.exp(pitch_logits))

        pitch_idx = np.random.choice(len(pitch_logits), p=pitch_logits)
        dur_pred = float(raw_preds["dur_output"][0][0])
        vel_pred = float(raw_preds["vel_output"][0][0])

        return pitch_idx, dur_pred, vel_pred


def build_small_model(vocab_size=128, seq_length=50):
    model = keras.Sequential([
        layers.Embedding(vocab_size, 64, input_length=seq_length),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(128),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(vocab_size, activation="softmax"),
    ])
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=optimizers.Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )
    return model
