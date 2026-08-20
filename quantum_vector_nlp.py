from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

SEED = 42
EMBEDDING_DIM = 50
DIMENSIONS = (50, 16, 8, 4)
NUMBER_OF_CLASSES = 3
NUMBER_OF_EPOCHS = 150
LEARNING_RATE = 0.03
TEST_SIZE = 0.20
NUMBER_OF_QUANTUM_LAYERS = 2

LABEL_NAMES = {
    0: "Military Conflict",
    1: "Diplomatic Event",
    2: "Economic Sanction",
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()


def load_dataset(csv_path: str | Path) -> tuple[list[str], np.ndarray]:
    sentences: list[str] = []
    labels: list[int] = []

    with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("CSV file has no header.")

        label_column = "label" if "label" in reader.fieldnames else "label_id"

        if "sentence" not in reader.fieldnames or label_column not in reader.fieldnames:
            raise ValueError(
                "CSV must contain 'sentence' and either 'label' or 'label_id'."
            )

        for row in reader:
            sentence = row["sentence"].strip()
            label = int(row[label_column])

            if not sentence:
                raise ValueError("Dataset contains an empty sentence.")

            if label not in LABEL_NAMES:
                raise ValueError(
                    f"Unsupported label {label}. Expected only 0, 1, or 2."
                )

            sentences.append(sentence)
            labels.append(label)

    if not sentences:
        raise ValueError("Dataset is empty.")

    if len(set(sentences)) != len(sentences):
        raise ValueError("Dataset contains duplicate sentences.")

    observed = set(labels)
    if observed != set(LABEL_NAMES):
        raise ValueError(
            f"Dataset must contain all 3 classes 0,1,2. Found: {sorted(observed)}"
        )

    return sentences, np.asarray(labels, dtype=np.int64)


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def tokenize(sentence: str) -> list[str]:
    return TOKEN_PATTERN.findall(sentence.lower())


def collect_vocabulary(sentences: Iterable[str]) -> set[str]:
    vocabulary: set[str] = set()
    for sentence in sentences:
        vocabulary.update(tokenize(sentence))
    return vocabulary


def load_glove_embeddings(
        glove_path: str | Path,
        required_words: Iterable[str],
        embedding_dim: int = EMBEDDING_DIM,
) -> dict[str, np.ndarray]:
    required_words = set(required_words)
    embeddings: dict[str, np.ndarray] = {}
    glove_path = Path(glove_path)

    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {glove_path}\n"
            "Place glove.6B.50d.txt in the same folder or pass --glove."
        )

    with glove_path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.rstrip().split()

            if len(parts) != embedding_dim + 1:
                continue

            word = parts[0]
            if word not in required_words:
                continue

            embeddings[word] = np.asarray(parts[1:], dtype=np.float64)

            if len(embeddings) == len(required_words):
                break

    return embeddings


def sentence_to_embedding(
        sentence: str,
        embeddings: dict[str, np.ndarray],
) -> np.ndarray:
    vectors = [
        embeddings[token]
        for token in tokenize(sentence)
        if token in embeddings
    ]

    if not vectors:
        raise ValueError(f"No GloVe words found for: {sentence!r}")

    return np.mean(vectors, axis=0)


def encode_sentences(
        sentences: Iterable[str],
        embeddings: dict[str, np.ndarray],
) -> np.ndarray:
    return np.vstack(
        [sentence_to_embedding(sentence, embeddings) for sentence in sentences]
    )


@dataclass
class FixedRandomProjector:
    input_dim: int
    output_dim: int
    seed: int = SEED

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed + self.output_dim)
        self.projection_matrix = rng.normal(
            loc=0.0,
            scale=1.0 / math.sqrt(self.output_dim),
            size=(self.input_dim, self.output_dim),
        )

    def transform(self, inputs: np.ndarray) -> np.ndarray:
        return inputs @ self.projection_matrix


def l2_normalize_rows(inputs: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(inputs, axis=1, keepdims=True)

    if np.any(norms < epsilon):
        raise ValueError("At least one vector has near-zero norm.")

    return inputs / norms


def prepare_dimension(
        x_train_50: np.ndarray,
        x_test_50: np.ndarray,
        dimension: int,
) -> tuple[np.ndarray, np.ndarray]:
    if dimension == EMBEDDING_DIM:
        x_train = x_train_50.copy()
        x_test = x_test_50.copy()
    else:
        projector = FixedRandomProjector(
            input_dim=EMBEDDING_DIM,
            output_dim=dimension,
            seed=SEED,
        )
        x_train = projector.transform(x_train_50)
        x_test = projector.transform(x_test_50)

    return l2_normalize_rows(x_train), l2_normalize_rows(x_test)


def amplitude_encoding_shape(dimension: int) -> tuple[int, int]:
    """
    Amplitude-encoding rule:
      padded_dimension = next power of two >= dimension
      number_of_qubits = log2(padded_dimension)

    Requested experiments:
      50 -> pad to 64 -> 6 qubits
      16 -> 16        -> 4 qubits
       8 -> 8         -> 3 qubits
       4 -> 4         -> 2 qubits
    """
    if dimension <= 0:
        raise ValueError("Dimension must be positive.")

    number_of_qubits = math.ceil(math.log2(dimension))
    padded_dimension = 2 ** number_of_qubits
    return number_of_qubits, padded_dimension


def pad_to_amplitude_dimension(samples: torch.Tensor, padded_dimension: int) -> torch.Tensor:
    """Pad the last feature dimension with zeros up to a power of two."""
    current_dimension = samples.shape[-1]
    if current_dimension == padded_dimension:
        return samples
    if current_dimension > padded_dimension:
        raise ValueError(
            f"Input has {current_dimension} features but padded dimension "
            f"is only {padded_dimension}."
        )
    padding_shape = list(samples.shape)
    padding_shape[-1] = padded_dimension - current_dimension
    padding = torch.zeros(padding_shape, dtype=samples.dtype, device=samples.device)
    return torch.cat([samples, padding], dim=-1)


def apply_amplitude_encoding(
        samples: torch.Tensor,
        number_of_qubits: int,
        padded_dimension: int,
) -> None:
    """
    Encode one sentence vector or a whole batch with amplitude encoding.

    Supported shapes:
      [dimension]             -> one sentence
      [batch_size, dimension] -> batched sentences

    PennyLane broadcasts the state preparation across the batch, avoiding
    one Python QNode execution per sentence.
    """
    samples = pad_to_amplitude_dimension(samples, padded_dimension)

    if samples.ndim not in (1, 2):
        raise ValueError(
            "Expected input with shape [dimension] or [batch_size, dimension]."
        )

    qml.AmplitudeEmbedding(
        features=samples,
        wires=range(number_of_qubits),
        pad_with=0.0,
        normalize=True,
    )


def ring_cnot(number_of_qubits: int) -> None:
    for qubit in range(number_of_qubits - 1):
        qml.CNOT(wires=[qubit, qubit + 1])

    if number_of_qubits > 2:
        qml.CNOT(wires=[number_of_qubits - 1, 0])


def apply_trainable_pqc(
        weights: torch.Tensor,
        number_of_qubits: int,
) -> None:
    """
    Trainable query/key block:
    RX -> RY -> RZ, ring CNOT, extra RY, then QFT.
    """
    for qubit in range(number_of_qubits):
        qml.RX(weights[qubit, 0], wires=qubit)
        qml.RY(weights[qubit, 1], wires=qubit)
        qml.RZ(weights[qubit, 2], wires=qubit)

    ring_cnot(number_of_qubits)

    for qubit in range(number_of_qubits):
        qml.RY(weights[qubit, 3], wires=qubit)

    qml.QFT(wires=range(number_of_qubits))


def create_amplitude_feature_circuit(
        input_dimension: int,
        number_of_layers: int,
):
    number_of_qubits, padded_dimension = amplitude_encoding_shape(input_dimension)

    device = qml.device(
        "default.qubit",
        wires=number_of_qubits,
    )

    @qml.qnode(
        device,
        interface="torch",
        diff_method="backprop",
    )
    def circuit(
            samples: torch.Tensor,
            weights: torch.Tensor,
    ):
        apply_amplitude_encoding(
            samples,
            number_of_qubits,
            padded_dimension,
        )

        for layer in range(number_of_layers):
            apply_trainable_pqc(
                weights[layer],
                number_of_qubits,
            )

        return tuple(
            qml.expval(qml.PauliX(qubit))
            for qubit in range(number_of_qubits)
        )

    return circuit, number_of_qubits, padded_dimension


class QuantumVectorClassifier(nn.Module):
    """
    Fair classical-comparison model.

    It keeps one sentence vector per sentence (same as classical),
    but uses two separate amplitude-encoded quantum feature circuits
    corresponding to query-like and key-like parameter sets.

    IMPORTANT:
    This is an amplitude-encoded quantum vector model, not the article's full graph model.
    The separate graph implementation is provided in the other file.
    """

    def __init__(
            self,
            input_dimension: int,
            number_of_classes: int = NUMBER_OF_CLASSES,
            number_of_layers: int = NUMBER_OF_QUANTUM_LAYERS,
    ) -> None:
        super().__init__()

        (
            self.query_circuit,
            self.number_of_qubits,
            self.padded_dimension,
        ) = create_amplitude_feature_circuit(
            input_dimension,
            number_of_layers,
        )

        (
            self.key_circuit,
            _,
            _,
        ) = create_amplitude_feature_circuit(
            input_dimension,
            number_of_layers,
        )

        self.query_weights = nn.Parameter(
            0.01 * torch.randn(
                number_of_layers,
                self.number_of_qubits,
                4,
                dtype=torch.float64,
            )
        )

        self.key_weights = nn.Parameter(
            0.01 * torch.randn(
                number_of_layers,
                self.number_of_qubits,
                4,
                dtype=torch.float64,
            )
        )

        self.output_layer = nn.Linear(
            2 * self.number_of_qubits,
            number_of_classes,
            dtype=torch.float64,
        )

    @staticmethod
    def _measurements_to_matrix(values) -> torch.Tensor:
        """
        PennyLane returns one tensor per measured qubit.

        Batched execution:
            tuple(n_qubits) of tensors with shape [batch_size]

        Convert to:
            [batch_size, n_qubits]
        """
        stacked = torch.stack(values)

        if stacked.ndim == 1:
            return stacked.unsqueeze(0)

        return stacked.transpose(0, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 2:
            raise ValueError(
                "Expected inputs with shape [batch_size, dimension]."
            )

        query_values = self.query_circuit(
            inputs,
            self.query_weights,
        )
        key_values = self.key_circuit(
            inputs,
            self.key_weights,
        )

        query_features = self._measurements_to_matrix(query_values)
        key_features = self._measurements_to_matrix(key_values)

        features = torch.cat(
            [query_features, key_features],
            dim=1,
        )

        return self.output_layer(features)


@dataclass
class QuantumResult:
    dimension: int
    padded_dimension: int
    number_of_qubits: int
    train_accuracy: float
    test_accuracy: float
    precision: float
    recall: float
    f1: float
    final_loss: float
    predictions: np.ndarray
    report: str


def train_quantum_model(
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        epochs: int = NUMBER_OF_EPOCHS,
        learning_rate: float = LEARNING_RATE,
) -> QuantumResult:
    input_dimension = x_train.shape[1]
    number_of_qubits, padded_dimension = amplitude_encoding_shape(input_dimension)

    model = QuantumVectorClassifier(input_dimension=input_dimension)

    x_train_tensor = torch.as_tensor(x_train, dtype=torch.float64)
    y_train_tensor = torch.as_tensor(y_train, dtype=torch.long)
    x_test_tensor = torch.as_tensor(x_test, dtype=torch.float64)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        logits = model(x_train_tensor)
        loss = criterion(logits, y_train_tensor)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss encountered.")

        loss.backward()
        optimizer.step()

        current_loss = float(loss.item())

        if current_loss < best_loss:
            best_loss = current_loss
            best_state = copy.deepcopy(model.state_dict())

        if (
                epoch == 0
                or (epoch + 1) % 25 == 0
                or epoch + 1 == epochs
        ):
            with torch.no_grad():
                pred = torch.argmax(logits, dim=1)
                acc = (
                    (pred == y_train_tensor)
                    .double()
                    .mean()
                    .item()
                )

            print(
                f"dimension={input_dimension:2d} | "
                f"padded={padded_dimension:2d} | "
                f"qubits={number_of_qubits} | "
                f"epoch={epoch + 1:3d} | "
                f"loss={current_loss:.6f} | "
                f"train_accuracy={acc:.3f}"
            )

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        train_predictions = torch.argmax(model(x_train_tensor), dim=1)
        test_predictions = torch.argmax(model(x_test_tensor), dim=1)

    train_array = train_predictions.cpu().numpy()
    test_array = test_predictions.cpu().numpy()

    train_accuracy = accuracy_score(y_train, train_array)
    test_accuracy = accuracy_score(y_test, test_array)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        test_array,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    return QuantumResult(
        dimension=input_dimension,
        padded_dimension=padded_dimension,
        number_of_qubits=number_of_qubits,
        train_accuracy=float(train_accuracy),
        test_accuracy=float(test_accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        final_loss=best_loss,
        predictions=test_array,
        report=classification_report(
            y_test,
            test_array,
            labels=[0, 1, 2],
            target_names=[
                LABEL_NAMES[0],
                LABEL_NAMES[1],
                LABEL_NAMES[2],
            ],
            zero_division=0,
        ),
    )


def print_summary(results: list[QuantumResult]) -> None:
    print("\n" + "=" * 115)
    print("QUANTUM VECTOR NLP RESULTS — AMPLITUDE ENCODING")
    print("=" * 115)

    header = (
        f"{'Dimension':>10} "
        f"{'Padded':>8} "
        f"{'Qubits':>8} "
        f"{'Train Acc':>12} "
        f"{'Test Acc':>12} "
        f"{'Precision':>12} "
        f"{'Recall':>12} "
        f"{'F1':>12} "
        f"{'Loss':>12}"
    )

    print(header)
    print("-" * len(header))

    for r in results:
        print(
            f"{r.dimension:>10} "
            f"{r.padded_dimension:>8} "
            f"{r.number_of_qubits:>8} "
            f"{r.train_accuracy:>12.3f} "
            f"{r.test_accuracy:>12.3f} "
            f"{r.precision:>12.3f} "
            f"{r.recall:>12.3f} "
            f"{r.f1:>12.3f} "
            f"{r.final_loss:>12.6f}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Quantum vector NLP experiment for any CSV size. "
            "Runs 50,16,8,4 dimensions with the same data pipeline "
            "as the classical baseline and amplitude encoding."
        )
    )
    parser.add_argument("dataset", type=str)
    parser.add_argument(
        "--glove",
        type=str,
        default="glove.6B.50d.txt",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataset_path = Path(args.dataset).resolve()
    glove_path = Path(args.glove).resolve()

    sentences, labels = load_dataset(dataset_path)

    train_sentences, test_sentences, train_labels, test_labels = train_test_split(
        sentences,
        labels,
        test_size=args.test_size,
        random_state=SEED,
        stratify=labels,
    )

    print(f"Dataset: {dataset_path}")
    print(f"Total:   {len(sentences)}")
    print(f"Train:   {len(train_sentences)}")
    print(f"Test:    {len(test_sentences)}")
    print("Classes: 3")

    vocabulary = collect_vocabulary(sentences)
    embeddings = load_glove_embeddings(
        glove_path,
        vocabulary,
    )

    missing_words = sorted(vocabulary - set(embeddings))
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Loaded GloVe:    {len(embeddings)}")
    print(f"Missing words:   {missing_words}")

    x_train_50 = encode_sentences(train_sentences, embeddings)
    x_test_50 = encode_sentences(test_sentences, embeddings)

    results: list[QuantumResult] = []

    for dimension in DIMENSIONS:
        print("\n" + "=" * 84)
        print(f"RUNNING QUANTUM VECTOR EXPERIMENT: 50 -> {dimension}")
        print("=" * 84)

        x_train, x_test = prepare_dimension(
            x_train_50,
            x_test_50,
            dimension,
        )

        set_seed(SEED)

        result = train_quantum_model(
            x_train,
            train_labels,
            x_test,
            test_labels,
        )

        results.append(result)

        print("\nClassification report:")
        print(result.report)

    print_summary(results)


if __name__ == "__main__":
    main()