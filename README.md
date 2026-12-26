# SEMA-FDNet

**Resilient Measurement Diagnosis for Pipelines: A Semantic-guided Multi-task Learning Approach under Fault Data Scarcity**

*Pre-publication method preview · PyTorch · Artificial inputs only*

A change in a pipeline measurement raises three questions. What kind of fault occurred? Which sensor is affected? When did it start? SEMA-FDNet uses a shared representation to address all three. Class attributes provide a second source of information for the fault-type decision.

## How it works

```mermaid
flowchart TD
    X["Multichannel window"] --> L["Transformer · temporal context"]
    X --> S["1D CNN · local patterns"]
    L --> M["Mean pooling"]
    S --> A["Attention pooling"]
    M --> F["Feature fusion"]
    A --> F
    P["Class attributes"] --> B["Semantic prototypes"]
    F --> Q["Semantic projection"]
    Q --> C["Cosine similarity"]
    B --> C
    F --> D["Type classifier"]
    C --> T["Fault type"]
    D --> T
    F --> H["Affected sensor"]
    F --> O["Onset within window"]
```

The Transformer summarizes changes across the window. The convolutional branch emphasizes local events such as a short impulse. A semantic projection compares the fused representation with one prototype per class. These similarity scores adjust the type logits. The sensor and onset heads read the fused features directly.

The study considers normal operation and five fault types — drift, spike, bias, stuck and missing. A fault descriptor can express amplitude, duration, burstiness, extent and recoverability. The preview uses random descriptors to illustrate the interface. It contains no calibrated class attributes.

## Try the forward pass

Use a fresh Python environment with a compatible CPU build of PyTorch. The example was designed for Python 3.9 or newer.

```sh
python -m pip install -r requirements.txt
python method.py
python -m unittest -v test_method
```

[method.py](method.py) creates two artificial windows and a random descriptor matrix. It prints tensor shapes without training a model or reading any files.

| Tensor | Example shape | Meaning |
|---|---|---|
| Input | `[2, 32, 8]` | Batch, time steps, measurement channels |
| Type logits | `[2, 6]` | Class scores after semantic adjustment |
| Sensor logits | `[2, 8]` | One score per input channel |
| Onset fraction | `[2]` | Relative position in each window |
| Prototype similarity | `[2, 6]` | Cosine similarity to each class prototype |

The parameters are randomly initialized. The numbers have no diagnostic interpretation. The [tests](test_method.py) check tensor shapes, output bounds and how reordering the descriptors changes the semantic scores.

## Release scope and citation

This repository illustrates the method while the manuscript is unpublished. The full experimental pipeline, measurements, weights and study-specific settings remain private. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the scope of verification.

If discussing this preview, cite the manuscript title above, identify it as unpublished and include the repository URL and commit used. Bibliographic details will depend on the final publication record. No license has been selected.
