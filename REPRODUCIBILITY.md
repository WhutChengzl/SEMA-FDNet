# What this preview verifies

The public example demonstrates the connections between two temporal encoders, a semantic prototype bank and three prediction heads. It uses compact, illustrative layers and generated tensors. A forward pass checks how information moves through the model. It cannot establish diagnostic performance.

| Material | Evidence and availability |
|---|---|
| Historical study | The original experiments remain internal. A separate archival review checked selected aggregate classification metrics against saved confusion matrices. That check does not establish end-to-end replication. |
| Method preview | The small PyTorch module is a new illustration. The branch sizes, positional features, tensor lengths and random descriptors are demonstration choices. |
| Verified behavior | The example runs without measurement files. Unit tests check the three output heads, finite values, descriptor ordering and invalid input shapes. |
| Experimental replication | No paper-level training, validation, calibration, generalization or performance result is claimed by this repository. |

## Boundaries

Inputs to the module are already windowed tensors in batch, time, channel order. The demonstration creates those tensors in memory. Its random seed makes the example repeatable within a compatible runtime. Exact floating-point values may vary across platforms.

The public files omit the recorded signals, curated attribute values, signal preparation, fault-generation protocols, training objectives and schedule, statistical decision rules, checkpoints, predictions and experimental reports. They also omit the study's evaluation and plotting scripts.

No data download, account, external service or model checkpoint is required after installing PyTorch. The example is intended for architectural inspection only.
