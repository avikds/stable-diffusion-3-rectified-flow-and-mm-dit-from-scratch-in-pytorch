"""
Small compatibility module for the Deep-ML Stable Diffusion 3 project.

The scaffold calls:

    import dml_data
    d = dml_data.load("sklearn-digits")

This module supplies that interface using scikit-learn's built-in
8x8 handwritten-digits dataset. The dataset ships with scikit-learn,
so no separate dataset file or network download is required.
"""

def load(name="sklearn-digits"):
    """Load a supported dataset and return a scikit-learn Bunch.

    For ``"sklearn-digits"``, the returned object has:
      - ``data``: array of shape (1797, 64), pixel values from 0 to 16
      - ``target``: array of shape (1797,), digit labels from 0 to 9
    """
    if name != "sklearn-digits":
        raise ValueError(
            f"Unsupported dataset {name!r}. "
            "This module supports only 'sklearn-digits'."
        )

    try:
        from sklearn.datasets import load_digits
    except ImportError as exc:
        raise ImportError(
            "The 'sklearn-digits' dataset loader requires scikit-learn. "
            "Install it in the same Python environment with:\n"
            "    python -m pip install scikit-learn"
        ) from exc

    dataset = load_digits()

    # Keep the interface explicit and fail early if an incompatible
    # scikit-learn dataset object is ever returned.
    if not hasattr(dataset, "data") or not hasattr(dataset, "target"):
        raise RuntimeError(
            "scikit-learn returned a dataset without 'data' and 'target'."
        )

    if dataset.data.shape != (1797, 64) or dataset.target.shape != (1797,):
        raise RuntimeError(
            "Unexpected sklearn-digits dataset dimensions: "
            f"data={dataset.data.shape}, target={dataset.target.shape}; "
            "expected (1797, 64) and (1797,)."
        )

    return dataset
