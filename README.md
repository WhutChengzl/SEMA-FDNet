# SEMA-FDNet

**Resilient Measurement Diagnosis for Pipelines: A Semantic-guided Multi-task Learning Approach under Fault Data Scarcity**

*PyTorch implementation of the SEMA-FDNet architecture*

A change in a pipeline measurement raises three questions. What kind of fault occurred? Which sensor is affected? When did it start? SEMA-FDNet uses a shared representation to address all three. Class attributes provide a second source of information for the fault-type decision.

## Architecture

The model receives a multichannel time window and encodes it through two complementary branches. A Transformer captures temporal context, while a one-dimensional CNN emphasizes local patterns. Their pooled features are fused into a shared representation.

Class attributes are mapped to semantic prototypes. The fused representation is projected into the same space and compared with each prototype by cosine similarity. The similarity scores contribute to the fault-type decision. Two additional heads estimate the affected sensor and the relative onset position within the window.

The method is designed for normal operation and five fault types — drift, spike, bias, stuck and missing. A fault descriptor can express amplitude, duration, burstiness, extent and recoverability. The example uses generated descriptors so that the interface can be exercised without external data.

## Try the forward pass

Use a fresh Python environment with a compatible CPU build of PyTorch. The example was designed for Python 3.9 or newer.

```sh
python -m pip install -r requirements.txt
python method.py
python -m unittest -v test_method
```

[method.py](method.py) creates two generated windows and a descriptor matrix. It prints tensor shapes without reading local files or requiring a dataset.

| Tensor | Example shape | Meaning |
|---|---|---|
| Input | `[2, 32, 8]` | Batch, time steps, measurement channels |
| Type logits | `[2, 6]` | Class scores after semantic adjustment |
| Sensor logits | `[2, 8]` | One score per input channel |
| Onset fraction | `[2]` | Relative position in each window |
| Prototype similarity | `[2, 6]` | Cosine similarity to each class prototype |

The parameters are randomly initialized for the example run. The [tests](test_method.py) check tensor shapes, output bounds and the effect of descriptor ordering on semantic scores.

## Scope and citation

This repository presents the architecture and a runnable generated-data example. Study-specific datasets, training configurations and evaluation records are maintained in the associated research project and are not required for the example above. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the verification scope.

When discussing the method, cite the manuscript title above and include the repository URL and commit used. Bibliographic details can be updated when the publication record is available. No license has been selected.
