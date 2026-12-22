"""Optional build-time tool for a deterministic, untrained pilot Core ML policy.

Requires coremltools and NumPy only to generate a model; KITT never imports them.
The model provides a conservative upper bound, not a trained predictor.
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".mlmodel" or args.output.exists():
        parser.error("output must be a new .mlmodel file")
    import coremltools as ct
    import numpy as np
    from coremltools.models import datatypes
    from coremltools.models.neural_network import NeuralNetworkBuilder

    builder = NeuralNetworkBuilder(
        [("features", datatypes.Array(4))], [("depth", datatypes.Array(1))],
        disable_rank5_shape_mapping=True,
    )
    # acceptance, offered fraction, expensive-round fraction, pressure
    builder.add_inner_product(
        name="draft_ceiling", W=np.array([[6.0, -1.0, -6.0, -4.0]], dtype=np.float32),
        b=np.array([2.0], dtype=np.float32), input_channels=4, output_channels=1,
        has_bias=True, input_name="features", output_name="depth",
    )
    builder.spec.description.metadata.shortDescription = (
        "Untrained pilot rule for a conservative speculative lookup ceiling"
    )
    ct.models.MLModel(builder.spec, skip_model_load=True).save(str(args.output))


if __name__ == "__main__":
    main()
