# Part B - Neural Network Challenger

## Task 17 - Architecture and parameter count

The target is cancelled, with positive class 1.

Stage 2 fitted preprocessing is reused as required.
Its statistics were learned on the full Part A training set,
including the later neural validation subset, but not the test set.

Input dimension: 37.

Architecture: Linear(64), BatchNorm, ReLU,
Linear(32), BatchNorm, ReLU, Linear(1).

All linear weights use He/Kaiming initialisation.
Linear-layer biases are initialised to zero.

| Layer | Trainable parameters |
| --- | --- |
| Input to hidden 1 | 2432 |
| BatchNorm 1 | 128 |
| Hidden 1 to hidden 2 | 2080 |
| BatchNorm 2 | 64 |
| Output | 33 |
| Manual total | 4737 |
| PyTorch total | 4737 |

Parameter count equality: PASS.

## Task 18 - Loss and optimiser

Weighted BCEWithLogitsLoss and Adam optimiser.

Positive class weight: 14.277445.

The weight is computed from the neural fitting subset only.

## Task 19 - Training protocol

Random seed: 42.
Device: CPU.
Stratified internal validation fraction: 0.20.
Batch size: 256. Training batches are shuffled.

Training rows: 7654.
Validation rows: 1914.

Training follows zero gradients, forward pass, loss,
backward pass and optimiser step.
Evaluation uses model.eval() and torch.no_grad().

## Task 20 - Learning-rate scheduler and early stopping

Scheduler: ReduceLROnPlateau on validation PR-AUC.
Initial learning rate: 0.001.
Reduction factor: 0.5.
Scheduler patience: 2.
Early stopping patience: 8.
Maximum epochs: 60.

| Epoch | Training loss | Validation PR-AUC | Learning rate used | Next learning rate | New best | Epochs without improvement |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.335999 | 0.208772 | 0.00100000 | 0.00100000 | Yes | 0 |
| 2 | 1.164932 | 0.254012 | 0.00100000 | 0.00100000 | Yes | 0 |
| 3 | 1.096814 | 0.281124 | 0.00100000 | 0.00100000 | Yes | 0 |
| 4 | 1.053275 | 0.307847 | 0.00100000 | 0.00100000 | Yes | 0 |
| 5 | 1.022088 | 0.308178 | 0.00100000 | 0.00100000 | Yes | 0 |
| 6 | 0.995304 | 0.318209 | 0.00100000 | 0.00100000 | Yes | 0 |
| 7 | 0.976291 | 0.303564 | 0.00100000 | 0.00100000 | No | 1 |
| 8 | 0.954115 | 0.306004 | 0.00100000 | 0.00100000 | No | 2 |
| 9 | 0.938279 | 0.297229 | 0.00100000 | 0.00050000 | No | 3 |
| 10 | 0.917783 | 0.293108 | 0.00050000 | 0.00050000 | No | 4 |
| 11 | 0.916796 | 0.297877 | 0.00050000 | 0.00050000 | No | 5 |
| 12 | 0.902983 | 0.291975 | 0.00050000 | 0.00025000 | No | 6 |
| 13 | 0.896379 | 0.294000 | 0.00025000 | 0.00025000 | No | 7 |
| 14 | 0.892182 | 0.296116 | 0.00025000 | 0.00025000 | No | 8 |

Best epoch: 6.
Best validation PR-AUC: 0.318209.
Epochs executed: 14.
Learning rate changed: True.
Early stopping triggered: True.

Best weights restored before final evaluation.

Checkpoint path: models/cancel_mlp.pt.
Checkpoint size: 25589 bytes.
Checkpoint SHA256: ea871d494d9203e15352e2fad70754b2dbd76ba8036161230800b64ca7c04d6c.

Maximum validation logit reload difference: 0.000000000000.

Checkpoint reload assertion at tolerance 1e-6: PASS.

## Task 21 - Held-out test comparison

Both models are evaluated on the same test orders.
PR-AUC is calculated as average precision.

Both thresholds use the Stage 2 business-cost rule:
INR 120 per false negative and INR 15 per false positive.

The Stage 2 threshold was chosen using training OOF predictions.
The neural threshold was chosen using validation predictions.
Neither threshold was chosen on the test set.

Neural threshold: 0.54.
Neural validation cost per 1000: 5305.642633.

| Model | Threshold | PR-AUC | Recall | Precision | Cost INR per 1000 |
| --- | --- | --- | --- | --- | --- |
| Weighted XGBoost | 0.570000 | 0.348836 | 0.636943 | 0.214133 | 5160.953177 |
| PyTorch MLP | 0.540000 | 0.297796 | 0.649682 | 0.162420 | 6057.692308 |

Stage 2 reproduction assertion: PASS.

### Serving recommendation

I recommend serving weighted XGBoost at the 0.57 threshold for now. My priority is to catch more cancellations, and the neural network caught 102 of 157 compared with 100 for XGBoost. However, those two additional detections came with more false alarms. XGBoost achieved higher precision (21.4% versus 16.2%) and PR-AUC (0.349 versus 0.298), saving about INR 897 per 1,000 orders. Its verified SHAP explanations also help support staff understand why an order was flagged.

Before deploying the neural network, I would optimise it to reduce false alarms while preserving recall and verify explanations for its predictions. I would also test whether combining both models improves recall at an acceptable cost.
