# Verification scope

The example demonstrates the connections between two temporal encoders, a semantic prototype bank and three prediction heads. It uses compact layers and generated tensors. A forward pass checks the model interface and data flow.

| Material | Evidence and availability |
|---|---|
| Historical study | The original experiments are documented in the associated research project. A separate archival review checked selected aggregate classification metrics against saved confusion matrices. That check is separate from this runnable example. |
| Method implementation | The compact PyTorch module provides an executable architecture reference. Branch sizes, positional features, tensor lengths and generated descriptors are example choices. |
| Verified behavior | The example runs without measurement files. Unit tests check the three output heads, finite values, descriptor ordering and invalid input shapes. |
| Experimental replication | This repository verifies the architecture interface and example execution. Paper-level training, validation, calibration, generalization and performance are evaluated in the associated research project. |

## Boundaries

Inputs to the module are already windowed tensors in batch, time, channel order. The demonstration creates those tensors in memory. Its random seed makes the example repeatable within a compatible runtime. Exact floating-point values may vary across platforms.

The example does not depend on recorded signals, curated attribute values, fault-generation protocols, checkpoints or experimental reports. Those study-specific materials belong to the associated research project, while this repository remains focused on the architecture interface and a self-contained example.

No data download, account, external service or model checkpoint is required after installing PyTorch. The example is intended for architectural inspection only.
