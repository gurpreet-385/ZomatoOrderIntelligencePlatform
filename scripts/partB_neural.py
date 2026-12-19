import copy
import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.partB_cancel import (
    classification_metrics,
    transformed_features,
    table,
)

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8

MODEL_PATH = Path("models/cancel_mlp.pt")
REPORT_PATH = Path("reports/partB_neural_challenger.md")


class CancelMLP(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        for layer in self.modules():

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):

        return self.network(x).squeeze(-1)


def evaluate_logits(model, features):

    model.eval()

    with torch.no_grad():

        logits = model(features)

    return logits


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    torch.use_deterministic_algorithms(True)

    device = torch.device("cpu")

    print("PART B - NEURAL NETWORK CHALLENGER")
    print("=" * 60)
    print("PyTorch:", torch.__version__)
    print("Device:", device)

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    train = pd.read_csv(
        "data/train.csv",
        keep_default_na=False,
        na_values=[""],
    )

    y_train = train["cancelled"].astype(int).to_numpy()

    stage2 = joblib.load(
        "models/cancel_pipeline.joblib"
    )

    threshold_data = json.loads(
        Path("models/cancel_threshold.json").read_text(
            encoding="utf-8"
        )
    )

    stage2_threshold = float(
        threshold_data["threshold"]
    )

    # Reuse Stage 2 fitted preprocessing without refitting.

    X_train = transformed_features(
        stage2,
        train,
    ).astype(np.float32)

    assert np.isfinite(X_train).all()

    input_dim = X_train.shape[1]

    fit_idx, val_idx = train_test_split(
        np.arange(len(train)),
        test_size=0.2,
        random_state=SEED,
        stratify=y_train,
    )

    assert set(fit_idx).isdisjoint(set(val_idx))

    X_fit = torch.tensor(
        X_train[fit_idx],
        dtype=torch.float32,
        device=device,
    )

    y_fit = torch.tensor(
        y_train[fit_idx],
        dtype=torch.float32,
        device=device,
    )

    X_val = torch.tensor(
        X_train[val_idx],
        dtype=torch.float32,
        device=device,
    )

    y_val = y_train[val_idx]

    print("Input feature count:", input_dim)
    print("Neural training rows:", len(fit_idx))
    print("Neural validation rows:", len(val_idx))

    # Task 17 - Architecture and parameter count.

    model = CancelMLP(input_dim).to(device)

    linear_1_params = input_dim * 64 + 64
    bn_1_params = 2 * 64

    linear_2_params = 64 * 32 + 32
    bn_2_params = 2 * 32

    output_params = 32 * 1 + 1

    manual_count = (
        linear_1_params
        + bn_1_params
        + linear_2_params
        + bn_2_params
        + output_params
    )

    framework_count = sum(
        p.numel()
        for p in model.parameters()
    )

    assert manual_count == framework_count

    print("\nNETWORK ARCHITECTURE")
    print(model)
    print("Manual parameter count:", manual_count)
    print("PyTorch parameter count:", framework_count)
    print("Parameter count assertion: PASS")

    # Task 18 - Weighted BCE and Adam.

    positive_count = int(y_fit.sum().item())
    negative_count = len(y_fit) - positive_count

    positive_weight = negative_count / positive_count

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight],
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=0.0,
        threshold_mode="abs",
    )

    print("Positive class weight:", positive_weight)

    # Task 19 - Mini-batch training.

    dataset = TensorDataset(X_fit, y_fit)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    best_ap = -np.inf
    best_epoch = None
    best_state = None
    best_validation_logits = None

    epochs_without_improvement = 0
    early_stopped = False

    epoch_history = []

    print("\nTRAINING STARTED", flush=True)

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_loss = 0.0

        current_lr = optimizer.param_groups[0]["lr"]

        for batch_x, batch_y in loader:

            # 1. Zero gradients.

            optimizer.zero_grad()

            # 2. Forward pass.

            logits = model(batch_x)

            # 3. Calculate loss.

            loss = criterion(logits, batch_y)

            # 4. Backpropagation.

            loss.backward()

            # 5. Update parameters.

            optimizer.step()

            total_loss += (
                loss.item() * len(batch_x)
            )

        epoch_loss = total_loss / len(dataset)

        # Validation without gradient tracking.

        validation_logits = evaluate_logits(
            model,
            X_val,
        )

        validation_probabilities = torch.sigmoid(
            validation_logits
        ).cpu().numpy()

        validation_ap = float(
            average_precision_score(
                y_val,
                validation_probabilities,
            )
        )

        assert np.isfinite(epoch_loss)
        assert np.isfinite(validation_ap)

        improved = validation_ap > best_ap

        if improved:

            best_ap = validation_ap
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_validation_logits = (
                validation_logits.detach().clone()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # Task 20 - Scheduler and early stopping.

        scheduler.step(validation_ap)

        next_lr = optimizer.param_groups[0]["lr"]

        epoch_history.append([
            epoch,
            epoch_loss,
            validation_ap,
            f"{current_lr:.8f}",
            f"{next_lr:.8f}",
            "Yes" if improved else "No",
            epochs_without_improvement,
        ])

        print(
            f"Epoch {epoch:02d} | "
            f"loss={epoch_loss:.6f} | "
            f"val_PR_AUC={validation_ap:.6f} | "
            f"lr={current_lr:.8f} | "
            f"next_lr={next_lr:.8f} | "
            f"patience={epochs_without_improvement}",
            flush=True,
        )

        if epochs_without_improvement >= PATIENCE:

            print(
                f"Early stopping triggered at epoch {epoch}."
            )

            early_stopped = True

            break

    assert best_state is not None

    model.load_state_dict(best_state)

    model.eval()

    torch.save(
        model.state_dict(),
        MODEL_PATH,
    )

    # Reload into a freshly constructed model.

    restored = CancelMLP(input_dim).to(device)

    restored.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True,
        )
    )

    restored.eval()

    restored_logits = evaluate_logits(
        restored,
        X_val,
    )

    torch.testing.assert_close(
        best_validation_logits,
        restored_logits,
        atol=1e-6,
        rtol=0,
    )

    maximum_reload_difference = float(
        torch.max(
            torch.abs(
                best_validation_logits - restored_logits
            )
        ).item()
    )

    print("\nBest epoch:", best_epoch)
    print("Best validation PR-AUC:", best_ap)
    print("Epochs executed:", len(epoch_history))
    print("Early stopping triggered:", early_stopped)
    print("Maximum reload difference:", maximum_reload_difference)
    print("Checkpoint reload assertion: PASS")

    # Select neural threshold using validation predictions only.

    val_probabilities = torch.sigmoid(
        restored_logits
    ).cpu().numpy()

    threshold_sweep = []

    for candidate_threshold in np.arange(5, 96) / 100:

        result = classification_metrics(
            y_val,
            val_probabilities,
            candidate_threshold,
        )

        threshold_sweep.append({
            "threshold": float(candidate_threshold),
            "cost": result["cost_per_1000"],
        })

    assert len(threshold_sweep) == 91

    optimum = min(
        threshold_sweep,
        key=lambda row: (
            row["cost"],
            row["threshold"],
        ),
    )

    neural_threshold = optimum["threshold"]

    print("\nNeural validation-selected threshold:", neural_threshold)
    print("Neural validation cost per 1000:", optimum["cost"])

    # Task 21 - Test evaluation.
    # No epoch or threshold choices occur after this point.

    test = pd.read_csv(
        "data/test.csv",
        keep_default_na=False,
        na_values=[""],
    )

    y_test = test["cancelled"].astype(int).to_numpy()

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    X_test = transformed_features(
        stage2,
        test,
    ).astype(np.float32)

    assert X_test.shape[1] == input_dim
    assert np.isfinite(X_test).all()

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
        device=device,
    )

    neural_logits = evaluate_logits(
        restored,
        X_test_tensor,
    )

    neural_probs = torch.sigmoid(
        neural_logits
    ).cpu().numpy()

    stage2_probs = stage2.predict_proba(test)[:, 1]

    stage2_metrics = classification_metrics(
        y_test,
        stage2_probs,
        stage2_threshold,
    )

    neural_metrics = classification_metrics(
        y_test,
        neural_probs,
        neural_threshold,
    )

    # Confirm Stage 2 results agree with its saved report data.

    saved_stage2_metrics = threshold_data[
        "test_selected_threshold_metrics"
    ]

    for metric in [
        "pr_auc",
        "precision",
        "recall",
        "cost_per_1000",
    ]:

        np.testing.assert_allclose(
            stage2_metrics[metric],
            saved_stage2_metrics[metric],
            atol=1e-6,
            rtol=0,
        )

    print("\nStage 2 reproduction assertion: PASS")

    print("\nFINAL HELD-OUT TEST COMPARISON")

    comparison = table(
        [
            "Model",
            "Threshold",
            "PR-AUC",
            "Recall",
            "Precision",
            "Cost INR per 1000",
        ],
        [
            [
                threshold_data["model"],
                stage2_threshold,
                stage2_metrics["pr_auc"],
                stage2_metrics["recall"],
                stage2_metrics["precision"],
                stage2_metrics["cost_per_1000"],
            ],
            [
                "PyTorch MLP",
                neural_threshold,
                neural_metrics["pr_auc"],
                neural_metrics["recall"],
                neural_metrics["precision"],
                neural_metrics["cost_per_1000"],
            ],
        ],
    )

    print(comparison)

    model_size = MODEL_PATH.stat().st_size

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    lr_changed = any(
        row[3] != row[4]
        for row in epoch_history
    )

    lines = [
        "# Part B - Neural Network Challenger",
        "",
        "## Task 17 - Architecture and parameter count",
        "",
        "The target is cancelled, with positive class 1.",
        "",
        "Stage 2 fitted preprocessing is reused as required.",
        "Its statistics were learned on the full Part A training set,",
        "including the later neural validation subset, but not the test set.",
        "",
        f"Input dimension: {input_dim}.",
        "",
        "Architecture: Linear(64), BatchNorm, ReLU,",
        "Linear(32), BatchNorm, ReLU, Linear(1).",
        "",
        "All linear weights use He/Kaiming initialisation.",
        "Linear-layer biases are initialised to zero.",
        "",
        table(
            ["Layer", "Trainable parameters"],
            [
                ["Input to hidden 1", linear_1_params],
                ["BatchNorm 1", bn_1_params],
                ["Hidden 1 to hidden 2", linear_2_params],
                ["BatchNorm 2", bn_2_params],
                ["Output", output_params],
                ["Manual total", manual_count],
                ["PyTorch total", framework_count],
            ],
        ),
        "",
        "Parameter count equality: PASS.",
        "",
        "## Task 18 - Loss and optimiser",
        "",
        "Weighted BCEWithLogitsLoss and Adam optimiser.",
        "",
        f"Positive class weight: {positive_weight:.6f}.",
        "",
        "The weight is computed from the neural fitting subset only.",
        "",
        "## Task 19 - Training protocol",
        "",
        "Random seed: 42.",
        "Device: CPU.",
        "Stratified internal validation fraction: 0.20.",
        "Batch size: 256. Training batches are shuffled.",
        "",
        f"Training rows: {len(fit_idx)}.",
        f"Validation rows: {len(val_idx)}.",
        "",
        "Training follows zero gradients, forward pass, loss,",
        "backward pass and optimiser step.",
        "Evaluation uses model.eval() and torch.no_grad().",
        "",
        "## Task 20 - Learning-rate scheduler and early stopping",
        "",
        "Scheduler: ReduceLROnPlateau on validation PR-AUC.",
        "Initial learning rate: 0.001.",
        "Reduction factor: 0.5.",
        "Scheduler patience: 2.",
        "Early stopping patience: 8.",
        "Maximum epochs: 60.",
        "",
        table(
            [
                "Epoch",
                "Training loss",
                "Validation PR-AUC",
                "Learning rate used",
                "Next learning rate",
                "New best",
                "Epochs without improvement",
            ],
            epoch_history,
        ),
        "",
        f"Best epoch: {best_epoch}.",
        f"Best validation PR-AUC: {best_ap:.6f}.",
        f"Epochs executed: {len(epoch_history)}.",
        f"Learning rate changed: {lr_changed}.",
        f"Early stopping triggered: {early_stopped}.",
        "",
        "Best weights restored before final evaluation.",
        "",
        f"Checkpoint path: {MODEL_PATH.as_posix()}.",
        f"Checkpoint size: {model_size} bytes.",
        f"Checkpoint SHA256: {model_hash}.",
        "",
        f"Maximum validation logit reload difference: "
        f"{maximum_reload_difference:.12f}.",
        "",
        "Checkpoint reload assertion at tolerance 1e-6: PASS.",
        "",
        "## Task 21 - Held-out test comparison",
        "",
        "Both models are evaluated on the same test orders.",
        "PR-AUC is calculated as average precision.",
        "",
        "Both thresholds use the Stage 2 business-cost rule:",
        "INR 120 per false negative and INR 15 per false positive.",
        "",
        "The Stage 2 threshold was chosen using training OOF predictions.",
        "The neural threshold was chosen using validation predictions.",
        "Neither threshold was chosen on the test set.",
        "",
        f"Neural threshold: {neural_threshold:.2f}.",
        f"Neural validation cost per 1000: {optimum['cost']:.6f}.",
        "",
        comparison,
        "",
        "Stage 2 reproduction assertion: PASS.",
        "",
        "### Serving recommendation",
        "",
        "Pending author interpretation of the measured comparison.",
        "Discuss predictive accuracy, interpretability and operating cost",
        "in no more than 150 words.",
        "",
    ]

    REPORT_PATH.write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )

    print("\nFINAL VERIFICATION")
    print("Parameter count equality: PASS")
    print("Checkpoint reload assertion: PASS")
    print("Stage 2 reproduction assertion: PASS")
    print("Learning rate changed:", lr_changed)
    print("Early stopping triggered:", early_stopped)
    print("Saved checkpoint:", MODEL_PATH)
    print("Checkpoint bytes:", model_size)
    print("Report:", REPORT_PATH)
    print("Neural training and evaluation completed.")
    print("Author serving recommendation remains pending.")


if __name__ == "__main__":
    main()
