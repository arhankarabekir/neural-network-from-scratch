# Neural Network from Scratch (NumPy)

Baseline code adapted to Python 3 from Michael Nielsen's book
*Neural Networks and Deep Learning*. Improvements in progress.

## Baseline
Layers [784, 30, 10], sigmoid, quadratic cost, 30 epochs, batch size 10, learning rate 3.0, seed 42.

Validation accuracy: 95.49% | Training time: 62.4 s

![Baseline curves](results/baseline.png)

## Results: vectorized vs baseline

| Version | Val. accuracy | Training time |
|---|---|---|
| Baseline (per-example loop) | 95.49% | ~63 s |
| Vectorized | 95.25% | 20.4 s |

**Findings:** Vectorizing backprop gave a ~3x speedup with no meaningful change in accuracy. The 0.24-point gap comes from floating-point rounding during gradient accumulation, since the gradients match Nielsen's `backprop` (`np.allclose`) on the same mini-batch. Single seed (42) on one machine.

`backprop_batch` can work with neural networks of any number of layers. It was tested against per-example `backprop` on `[784, 30, 10]` and `[784, 30, 20, 10]`.