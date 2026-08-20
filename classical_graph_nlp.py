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


def load_dataset(csv_path: str | Path) -> tuple[list[str], np.ndarray]:
    sentences: list[str] = []
    labels: list[int] = []

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError("CSV has no header.")

        label_col = "label" if "label" in reader.fieldnames else "label_id"

        if "sentence" not in reader.fieldnames or label_col not in reader.fieldnames:
            raise ValueError(
                "CSV must contain 'sentence' and either 'label' or 'label_id'."
            )

        for row in reader:
            sentence = row["sentence"].strip()
            label = int(row[label_col])

            if not sentence:
                raise ValueError("Dataset contains an empty sentence.")

            if label not in LABEL_NAMES:
                raise ValueError(
                    f"Unsupported label {label}. Only 0, 1, 2 are allowed."
                )

            sentences.append(sentence)
            labels.append(label)

    if not sentences:
        raise ValueError("Dataset is empty.")

    if len(set(sentences)) != len(sentences):
        raise ValueError("Dataset contains duplicate sentences.")

    if set(labels) != {0, 1, 2}:
        raise ValueError(
            f"Dataset must contain all three classes 0,1,2. Found {sorted(set(labels))}."
        )

    return sentences, np.asarray(labels, dtype=np.int64)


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
) -> dict[str, np.ndarray]:
    glove_path = Path(glove_path)

    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {glove_path}\n"
            "Place glove.6B.50d.txt in the same folder or pass --glove."
        )

    required_words = set(required_words)
    embeddings: dict[str, np.ndarray] = {}

    with glove_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split()

            if len(parts) != EMBEDDING_DIM + 1:
                continue

            word = parts[0]

            if word not in required_words:
                continue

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
        if self.output_dim == self.input_dim:
            self.matrix = np.eye(
                self.input_dim,
                dtype=np.float64,
            )
        else:
            rng = np.random.default_rng(
                self.seed + self.output_dim
            )

            self.matrix = rng.normal(
                loc=0.0,
                scale=1.0 / math.sqrt(self.output_dim),
                size=(self.input_dim, self.output_dim),
            )

    def transform_vector(
            self,
            vector: np.ndarray,
    ) -> np.ndarray:
        return vector @ self.matrix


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
        raise ValueError(
            f"No GloVe tokens were found for sentence: {sentence!r}"
        )

    projector = FixedRandomProjector(
        input_dim=EMBEDDING_DIM,
        output_dim=dimension,
        seed=SEED,
    )

    projected = np.vstack(
        [
            projector.transform_vector(vector)
            for vector in token_vectors
        ]
    )

    norms = np.linalg.norm(
        projected,
        axis=1,
        keepdims=True,
    )

    projected = projected / np.clip(
        norms,
        1e-12,
        None,
    )

    return projected


class ClassicalTransformerConv(nn.Module):
    def __init__(
            self,
            dimension: int,
    ) -> None:
        super().__init__()

        self.dimension = dimension

        self.query_projection = nn.Linear(
            dimension,
            dimension,
            bias=False,
            dtype=torch.float64,
        )

        self.key_projection = nn.Linear(
            dimension,
            dimension,
            bias=False,
            dtype=torch.float64,
        )

        self.value_projection = nn.Linear(
            dimension,
            dimension,
            bias=False,
            dtype=torch.float64,
        )

    def forward(
            self,
            nodes: torch.Tensor,
    ) -> torch.Tensor:
        """
        nodes:
            [number_of_tokens, dimension]

        A fully connected graph is represented implicitly:
        every node attends to every token node.
        """

        queries = self.query_projection(nodes)
        keys = self.key_projection(nodes)
        values = self.value_projection(nodes)

        scores = (
                         queries @ keys.T
                 ) / math.sqrt(self.dimension)

        attention = torch.softmax(
            scores,
            dim=1,
        )

        messages = attention @ values

        updated_nodes = nodes + messages

        return updated_nodes


class ClassicalGraphClassifier(nn.Module):
    def __init__(
            self,
            dimension: int,
            number_of_classes: int = NUMBER_OF_CLASSES,
    ) -> None:
        super().__init__()

        self.dimension = dimension

        self.transformer_conv = ClassicalTransformerConv(
            dimension
        )

        self.classification_head = nn.Linear(
            dimension,
            number_of_classes,
            dtype=torch.float64,
        )

    def forward_one(
            self,
            graph_nodes: torch.Tensor,
    ) -> torch.Tensor:
        updated_nodes = self.transformer_conv(
            graph_nodes
        )

        graph_vector = torch.mean(
            updated_nodes,
            dim=0,
        )

        return self.classification_head(
            graph_vector
        )

    def forward(
            self,
            graphs: list[torch.Tensor],
    ) -> torch.Tensor:
        return torch.stack(
            [
                self.forward_one(graph)
                for graph in graphs
            ]
        )


@dataclass
class ClassicalGraphResult:
    dimension: int
    train_accuracy: float
    test_accuracy: float
    precision: float
    recall: float
    f1: float
    final_loss: float
    predictions: np.ndarray
    report: str


def train_classical_graph_model(
        train_sentences: list[str],
        train_labels: np.ndarray,
        test_sentences: list[str],
        test_labels: np.ndarray,
        embeddings: dict[str, np.ndarray],
        dimension: int,
        number_of_epochs: int = NUMBER_OF_EPOCHS,
        learning_rate: float = LEARNING_RATE,
) -> ClassicalGraphResult:
    train_graphs = [
        torch.as_tensor(
            sentence_to_graph(
                sentence,
                embeddings,
                dimension,
            ),
            dtype=torch.float64,
        )
        for sentence in train_sentences
    ]

    test_graphs = [
        torch.as_tensor(
            sentence_to_graph(
                sentence,
                embeddings,
                dimension,
            ),
            dtype=torch.float64,
        )
        for sentence in test_sentences
    ]

    y_train_tensor = torch.as_tensor(
        train_labels,
        dtype=torch.long,
    )

    model = ClassicalGraphClassifier(
        dimension=dimension,
        number_of_classes=NUMBER_OF_CLASSES,
    )

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    best_loss = float("inf")
    best_model_state = copy.deepcopy(
        model.state_dict()
    )

    for epoch in range(number_of_epochs):
        model.train()
        optimizer.zero_grad()

        train_logits = model(train_graphs)

        loss = loss_function(
            train_logits,
            y_train_tensor,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss for dimension {dimension}."
            )

        loss.backward()
        optimizer.step()

        current_loss = float(loss.item())

        if current_loss < best_loss:
            best_loss = current_loss
            best_model_state = copy.deepcopy(
                model.state_dict()
            )

        if (
                epoch == 0
                or (epoch + 1) % 25 == 0
                or epoch + 1 == number_of_epochs
        ):
            with torch.no_grad():
                train_predictions = torch.argmax(
                    train_logits,
                    dim=1,
                )

                train_accuracy = (
                        train_predictions
                        == y_train_tensor
                ).double().mean().item()

            print(
                f"dimension={dimension:2d} | "
                f"epoch={epoch + 1:3d} | "
                f"loss={current_loss:.6f} | "
                f"train_accuracy={train_accuracy:.3f}"
            )

    model.load_state_dict(
        best_model_state
    )

    model.eval()

    with torch.no_grad():
        train_logits = model(train_graphs)
        test_logits = model(test_graphs)

        train_predictions = torch.argmax(
            train_logits,
            dim=1,
        )

        test_predictions = torch.argmax(
            test_logits,
            dim=1,
        )

    train_predictions_array = (
        train_predictions.cpu().numpy()
    )

    test_predictions_array = (
        test_predictions.cpu().numpy()
    )

    train_accuracy = accuracy_score(
        train_labels,
        train_predictions_array,
    )

    test_accuracy = accuracy_score(
        test_labels,
        test_predictions_array,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            test_labels,
            test_predictions_array,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
    )

    report = classification_report(
        test_labels,
        test_predictions_array,
        labels=[0, 1, 2],
        target_names=[
            LABEL_NAMES[0],
            LABEL_NAMES[1],
            LABEL_NAMES[2],
        ],
        zero_division=0,
    )

    return ClassicalGraphResult(
        dimension=dimension,
        train_accuracy=float(train_accuracy),
        test_accuracy=float(test_accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        final_loss=best_loss,
        predictions=test_predictions_array,
        report=report,
    )


def print_summary(
        results: list[ClassicalGraphResult],
) -> None:
    print("\n" + "=" * 104)
    print("CLASSICAL GRAPH TRANSFORMER NLP RESULTS")
    print("=" * 104)

    header = (
        f"{'Dimension':>10} "
        f"{'Train Acc':>12} "
        f"{'Test Acc':>12} "
        f"{'Precision':>12} "
        f"{'Recall':>12} "
        f"{'F1':>12} "
        f"{'Loss':>12}"
    )

    print(header)
    print("-" * len(header))

    for result in results:
        print(
            f"{result.dimension:>10} "
            f"{result.train_accuracy:>12.3f} "
            f"{result.test_accuracy:>12.3f} "
            f"{result.precision:>12.3f} "
            f"{result.recall:>12.3f} "
            f"{result.f1:>12.3f} "
            f"{result.final_loss:>12.6f}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classical Graph Transformer counterpart to the "
            "article-adapted Quantum Graph Transformer. "
            "Works with any CSV dataset size."
        )
    )

    parser.add_argument(
        "dataset",
        type=str,
        help="CSV dataset path.",
    )

    parser.add_argument(
        "--glove",
        type=str,
        default="glove.6B.50d.txt",
        help="Path to glove.6B.50d.txt",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Test fraction, default 0.20",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataset_path = Path(
        args.dataset
    ).resolve()

    glove_path = Path(
        args.glove
    ).resolve()

    sentences, labels = load_dataset(
        dataset_path
    )

    (
        train_sentences,
        test_sentences,
        train_labels,
        test_labels,
    ) = train_test_split(
        sentences,
        labels,
        test_size=args.test_size,
        random_state=SEED,
        stratify=labels,
    )

    vocabulary = collect_vocabulary(
        sentences
    )

    embeddings = load_glove_embeddings(
        glove_path,
        vocabulary,
    )

    missing_words = sorted(
        vocabulary - set(embeddings)
    )

    print(f"Dataset:          {dataset_path}")
    print(f"GloVe:            {glove_path}")
    print(f"Total sentences:  {len(sentences)}")
    print(f"Training:         {len(train_sentences)}")
    print(f"Testing:          {len(test_sentences)}")
    print("Classes:          3")
    print("Graph:            fully connected token graph")
    print("Attention:        classical scaled dot-product")
    print(f"Vocabulary size:  {len(vocabulary)}")
    print(f"Loaded GloVe:     {len(embeddings)}")
    print(f"Missing words:    {missing_words}")

    results: list[ClassicalGraphResult] = []

    for dimension in DIMENSIONS:
        print("\n" + "=" * 84)
        print(
            f"RUNNING CLASSICAL GRAPH TRANSFORMER: "
            f"50 -> {dimension}"
        )
        print("=" * 84)

        set_seed(SEED)

        result = train_classical_graph_model(
            train_sentences=train_sentences,
            train_labels=train_labels,
            test_sentences=test_sentences,
            test_labels=test_labels,
            embeddings=embeddings,
            dimension=dimension,
        )

        results.append(result)

        print("\nPredicted labels:")
        print(result.predictions)

        print("\nClassification report:")
        print(result.report)

    print_summary(results)


if __name__ == "__main__":
    main()