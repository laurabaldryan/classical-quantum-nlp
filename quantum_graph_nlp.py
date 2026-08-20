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

LABEL_NAMES = {
    0: "Military Conflict",
    1: "Diplomatic Event",
    2: "Economic Sanction",
}

TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()


def tokenize(sentence: str) -> list[str]:
    return TOKEN_PATTERN.findall(sentence.lower())


def load_dataset(csv_path: str | Path) -> tuple[list[str], np.ndarray]:
    sentences, labels = [], []

    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header.")

        label_col = "label" if "label" in reader.fieldnames else "label_id"

        if "sentence" not in reader.fieldnames or label_col not in reader.fieldnames:
            raise ValueError("CSV needs sentence and label/label_id columns.")

        for row in reader:
            sentence = row["sentence"].strip()
            label = int(row[label_col])

            if label not in LABEL_NAMES:
                raise ValueError("Only labels 0, 1, 2 are supported.")

            sentences.append(sentence)
            labels.append(label)

    if set(labels) != {0, 1, 2}:
        raise ValueError("Dataset must contain all three classes.")

    return sentences, np.asarray(labels, dtype=np.int64)


def collect_vocabulary(sentences: Iterable[str]) -> set[str]:
    vocab = set()
    for sentence in sentences:
        vocab.update(tokenize(sentence))
    return vocab


def load_glove_embeddings(
        glove_path: str | Path,
        required_words: Iterable[str],
) -> dict[str, np.ndarray]:
    required_words = set(required_words)
    embeddings = {}

    with Path(glove_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split()

            if len(parts) != 51:
                continue

            word = parts[0]

            if word in required_words:
                embeddings[word] = np.asarray(
                    parts[1:],
                    dtype=np.float64,
                )

            if len(embeddings) == len(required_words):
                break

    return embeddings


@dataclass
class FixedRandomProjector:
    input_dim: int
    output_dim: int
    seed: int = SEED

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed + self.output_dim)
        self.matrix = rng.normal(
            0.0,
            1.0 / math.sqrt(self.output_dim),
            size=(self.input_dim, self.output_dim),
        )

    def transform_vector(self, vector: np.ndarray) -> np.ndarray:
        if self.output_dim == self.input_dim:
            return vector.copy()
        return vector @ self.matrix


def amplitude_encoding_shape(dimension: int) -> tuple[int, int]:
    """Return qubits and padded dimension for amplitude encoding.

    A d-dimensional vector requires n = ceil(log2(d)) qubits and is
    zero-padded to 2**n amplitudes when d is not already a power of two.
    """
    n = math.ceil(math.log2(dimension))
    padded_dimension = 2 ** n
    return n, padded_dimension


def ring_cnot(n: int) -> None:
    for q in range(n - 1):
        qml.CNOT(wires=[q, q + 1])
    if n > 2:
        qml.CNOT(wires=[n - 1, 0])


def create_qk_circuit(dimension: int):
    """
    Create the Q/K circuit using amplitude encoding.

    The circuit accepts either:
      [dimension]                   one token node
      [number_of_nodes, dimension] a batch of token nodes

    The second form uses PennyLane parameter broadcasting, avoiding
    one Python QNode execution per token.
    """
    n, padded_dimension = amplitude_encoding_shape(dimension)
    device = qml.device(
        "default.qubit",
        wires=n,
        shots=None,
    )

    @qml.qnode(
        device,
        interface="torch",
        diff_method="backprop",
    )
    def circuit(
            features: torch.Tensor,
            weights: torch.Tensor,
    ):
        if features.ndim not in (1, 2):
            raise ValueError(
                "features must have shape [dimension] or "
                "[number_of_nodes, dimension]."
            )

        qml.AmplitudeEmbedding(
            features=features,
            wires=range(n),
            pad_with=0.0,
            normalize=True,
        )

        ring_cnot(n)

        for q in range(n):
            qml.RX(weights[q, 0], wires=q)
            qml.RY(weights[q, 1], wires=q)
            qml.RZ(weights[q, 2], wires=q)

        ring_cnot(n)

        for q in range(n):
            qml.RY(weights[q, 3], wires=q)

        qml.QFT(wires=range(n))

        return tuple(
            qml.expval(qml.PauliX(q))
            for q in range(n)
        )

    return circuit, n, padded_dimension


class ArticleQTransformerConv(nn.Module):
    """
    Amplitude-encoded QTransformerConv:
      - token nodes
      - fully connected attention inside each sentence
      - quantum Q/K
      - classical value projection
      - scaled dot-product + softmax
      - residual message passing

    Performance fix:
    all token nodes from a batch of sentences are sent through the
    QNode together using PennyLane broadcasting.
    """

    def __init__(self, dimension: int) -> None:
        super().__init__()

        self.dimension = dimension
        self.q_circuit, self.n_qubits, self.padded_dimension = (
            create_qk_circuit(dimension)
        )
        self.k_circuit, _, _ = create_qk_circuit(dimension)

        self.theta = nn.Parameter(
            0.01 * torch.randn(
                self.n_qubits,
                4,
                dtype=torch.float64,
            )
        )
        self.phi = nn.Parameter(
            0.01 * torch.randn(
                self.n_qubits,
                4,
                dtype=torch.float64,
            )
        )

        self.value_projection = nn.Linear(
            dimension,
            dimension,
            dtype=torch.float64,
        )

    @staticmethod
    def _measurements_to_matrix(values) -> torch.Tensor:
        stacked = torch.stack(values)

        if stacked.ndim == 1:
            return stacked.unsqueeze(0)

        return stacked.transpose(0, 1)

    def quantum_q_batch(
            self,
            nodes: torch.Tensor,
    ) -> torch.Tensor:
        values = self.q_circuit(
            nodes,
            self.theta,
        )
        return self._measurements_to_matrix(values)

    def quantum_k_batch(
            self,
            nodes: torch.Tensor,
    ) -> torch.Tensor:
        values = self.k_circuit(
            nodes,
            self.phi,
        )
        return self._measurements_to_matrix(values)

    def forward_batch(
            self,
            graphs: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """
        Run Q and K quantum circuits only ONCE each for all token nodes
        in the current dataset batch, then split back into sentences.
        """
        lengths = [graph.shape[0] for graph in graphs]

        all_nodes = torch.cat(
            graphs,
            dim=0,
        )

        all_queries = self.quantum_q_batch(all_nodes)
        all_keys = self.quantum_k_batch(all_nodes)
        all_values = self.value_projection(all_nodes)

        outputs: list[torch.Tensor] = []
        offset = 0

        for length in lengths:
            next_offset = offset + length

            nodes = all_nodes[offset:next_offset]
            queries = all_queries[offset:next_offset]
            keys = all_keys[offset:next_offset]
            values = all_values[offset:next_offset]

            scale = math.sqrt(self.n_qubits)

            scores = (
                             queries @ keys.T
                     ) / scale

            attention = torch.softmax(
                scores,
                dim=1,
            )

            messages = attention @ values

            outputs.append(
                nodes + messages
            )

            offset = next_offset

        return outputs


class AmplitudeQuantumGraphClassifier(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()

        self.conv = ArticleQTransformerConv(
            dimension
        )

        self.classifier = nn.Linear(
            dimension,
            NUMBER_OF_CLASSES,
            dtype=torch.float64,
        )

    def forward(
            self,
            graphs: list[torch.Tensor],
    ) -> torch.Tensor:
        updated_graphs = self.conv.forward_batch(
            graphs
        )

        pooled = torch.stack(
            [
                torch.mean(nodes, dim=0)
                for nodes in updated_graphs
            ]
        )

        return self.classifier(pooled)


def sentence_to_graph(
        sentence: str,
        embeddings: dict[str, np.ndarray],
        dimension: int,
) -> np.ndarray:
    token_vectors = [
        embeddings[token]
        for token in tokenize(sentence)
        if token in embeddings
    ]

    if not token_vectors:
        raise ValueError(f"No GloVe tokens for sentence: {sentence!r}")

    projector = FixedRandomProjector(
        input_dim=EMBEDDING_DIM,
        output_dim=dimension,
        seed=SEED,
    )

    projected = np.vstack(
        [projector.transform_vector(v) for v in token_vectors]
    )

    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    return projected / np.clip(norms, 1e-12, None)


@dataclass
class GraphResult:
    dimension: int
    padded_dimension: int
    qubits: int
    train_accuracy: float
    test_accuracy: float
    precision: float
    recall: float
    f1: float
    loss: float
    report: str


def train_graph_model(
        train_sentences: list[str],
        train_labels: np.ndarray,
        test_sentences: list[str],
        test_labels: np.ndarray,
        embeddings: dict[str, np.ndarray],
        dimension: int,
) -> GraphResult:
    train_graphs = [
        torch.as_tensor(
            sentence_to_graph(s, embeddings, dimension),
            dtype=torch.float64,
        )
        for s in train_sentences
    ]
    test_graphs = [
        torch.as_tensor(
            sentence_to_graph(s, embeddings, dimension),
            dtype=torch.float64,
        )
        for s in test_sentences
    ]

    y_train = torch.as_tensor(train_labels, dtype=torch.long)

    model = AmplitudeQuantumGraphClassifier(dimension)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(NUMBER_OF_EPOCHS):
        model.train()
        optimizer.zero_grad()

        logits = model(train_graphs)
        loss = criterion(logits, y_train)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()
        optimizer.step()

        current_loss = float(loss.item())

        if current_loss < best_loss:
            best_loss = current_loss
            best_state = copy.deepcopy(model.state_dict())

        if (
                epoch == 0
                or (epoch + 1) % 25 == 0
                or epoch + 1 == NUMBER_OF_EPOCHS
        ):
            with torch.no_grad():
                pred = torch.argmax(logits, dim=1)
                acc = (pred == y_train).double().mean().item()

            print(
                f"dimension={dimension:2d} | "
                f"epoch={epoch + 1:3d} | "
                f"loss={current_loss:.6f} | "
                f"train_accuracy={acc:.3f}"
            )

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        train_pred = torch.argmax(model(train_graphs), dim=1).cpu().numpy()
        test_pred = torch.argmax(model(test_graphs), dim=1).cpu().numpy()

    train_accuracy = accuracy_score(train_labels, train_pred)
    test_accuracy = accuracy_score(test_labels, test_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels,
        test_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    qubits, padded = amplitude_encoding_shape(dimension)

    return GraphResult(
        dimension=dimension,
        padded_dimension=padded,
        qubits=qubits,
        train_accuracy=float(train_accuracy),
        test_accuracy=float(test_accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        loss=best_loss,
        report=classification_report(
            test_labels,
            test_pred,
            labels=[0, 1, 2],
            target_names=[
                LABEL_NAMES[0],
                LABEL_NAMES[1],
                LABEL_NAMES[2],
            ],
            zero_division=0,
        ),
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Amplitude-encoded Quantum Graph Transformer for any CSV "
            "with the same 3 event classes."
        )
    )
    parser.add_argument("dataset")
    parser.add_argument("--glove", default="glove.6B.50d.txt")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    sentences, labels = load_dataset(args.dataset)

    train_sentences, test_sentences, train_labels, test_labels = train_test_split(
        sentences,
        labels,
        test_size=args.test_size,
        random_state=SEED,
        stratify=labels,
    )

    vocabulary = collect_vocabulary(sentences)
    embeddings = load_glove_embeddings(args.glove, vocabulary)

    print(f"Total sentences: {len(sentences)}")
    print(f"Training:        {len(train_sentences)}")
    print(f"Testing:         {len(test_sentences)}")
    print("Graph:           fully connected token graph")
    print("Classes:         3")

    results = []

    for dimension in DIMENSIONS:
        print("\n" + "=" * 84)
        print(f"AMPLITUDE-ENCODED QGT: 50 -> {dimension}")
        print("=" * 84)

        set_seed(SEED)

        result = train_graph_model(
            train_sentences,
            train_labels,
            test_sentences,
            test_labels,
            embeddings,
            dimension,
        )

        results.append(result)
        print(result.report)

    print("\n" + "=" * 120)
    print("AMPLITUDE-ENCODED QUANTUM GRAPH NLP RESULTS")
    print("=" * 120)

    print(
        f"{'Dimension':>10} {'Padded':>8} {'Qubits':>8} "
        f"{'Train Acc':>12} {'Test Acc':>12} {'Precision':>12} "
        f"{'Recall':>12} {'F1':>12} {'Loss':>12}"
    )

    for r in results:
        print(
            f"{r.dimension:>10} {r.padded_dimension:>8} {r.qubits:>8} "
            f"{r.train_accuracy:>12.3f} {r.test_accuracy:>12.3f} "
            f"{r.precision:>12.3f} {r.recall:>12.3f} "
            f"{r.f1:>12.3f} {r.loss:>12.6f}"
        )


if __name__ == "__main__":
    main()