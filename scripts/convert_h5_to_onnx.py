"""Convert the Keras CRNN-CTC `.h5` captcha model to ONNX format.

This script reads the weights directly from the Keras HDF5 file (no TensorFlow
installation required) and constructs an equivalent ONNX graph with dynamic batch
size support.

Usage:
    python scripts/convert_h5_to_onnx.py \
        --input final.captcha.20220911.10_000.h5 \
        --output src/captcha_onnx/models/default.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _reorder_lstm_gates_ifco_to_iofc(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Reorder Keras LSTM gate order (i, f, c, o) to ONNX order (i, o, f, c)."""
    i, f, c, o = np.split(arr, 4, axis=axis)
    return np.concatenate([i, o, f, c], axis=axis)


def _load_bidirectional_lstm_weights(
    weights_group: h5py.Group,
    layer_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load forward/backward Keras LSTM weights and pack them for ONNX LSTM."""
    layer_grp = weights_group[layer_name][layer_name]
    fwd_key = next(k for k in layer_grp if k.startswith("forward_"))
    bwd_key = next(k for k in layer_grp if k.startswith("backward_"))

    def _extract_dir(dir_grp: h5py.Group) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cell_key = next(iter(dir_grp.keys()))
        cell = dir_grp[cell_key]
        kernel = _reorder_lstm_gates_ifco_to_iofc(cell["kernel:0"][:], axis=-1).T
        rec_kernel = _reorder_lstm_gates_ifco_to_iofc(
            cell["recurrent_kernel:0"][:], axis=-1
        ).T
        bias = _reorder_lstm_gates_ifco_to_iofc(cell["bias:0"][:], axis=-1)
        # ONNX LSTM bias has shape [num_directions, 8 * hidden_size] = [Wb, Rb].
        onnx_bias = np.concatenate([bias, np.zeros_like(bias)], axis=0)
        return (
            kernel.astype(np.float32),
            rec_kernel.astype(np.float32),
            onnx_bias.astype(np.float32),
        )

    w_fwd, r_fwd, b_fwd = _extract_dir(layer_grp[fwd_key])
    w_bwd, r_bwd, b_bwd = _extract_dir(layer_grp[bwd_key])

    w = np.stack([w_fwd, w_bwd], axis=0)
    r = np.stack([r_fwd, r_bwd], axis=0)
    b = np.stack([b_fwd, b_bwd], axis=0)
    return w, r, b


def convert_h5_to_onnx(input_path: Path, output_path: Path, opset: int = 17) -> None:
    """Convert the Keras CRNN `.h5` model to an ONNX model file."""
    with h5py.File(input_path, "r") as f:
        mw = f["model_weights"]

        # Conv1: Keras (kH, kW, Cin, Cout) -> ONNX (Cout, Cin, kH, kW)
        conv1_w = np.transpose(mw["Conv1"]["Conv1"]["kernel:0"][:], (3, 2, 0, 1)).astype(
            np.float32
        )
        conv1_b = mw["Conv1"]["Conv1"]["bias:0"][:].astype(np.float32)

        # Conv2
        conv2_w = np.transpose(mw["Conv2"]["Conv2"]["kernel:0"][:], (3, 2, 0, 1)).astype(
            np.float32
        )
        conv2_b = mw["Conv2"]["Conv2"]["bias:0"][:].astype(np.float32)

        # Dense1
        dense1_w = mw["dense1"]["dense1"]["kernel:0"][:].astype(np.float32)
        dense1_b = mw["dense1"]["dense1"]["bias:0"][:].astype(np.float32)

        # Bidirectional LSTM 1 (hidden_size = 128)
        lstm1_w, lstm1_r, lstm1_b = _load_bidirectional_lstm_weights(mw, "bidirectional")

        # Bidirectional LSTM 2 (hidden_size = 64)
        lstm2_w, lstm2_r, lstm2_b = _load_bidirectional_lstm_weights(
            mw, "bidirectional_1"
        )

        # Dense2
        dense2_w = mw["dense2"]["dense2"]["kernel:0"][:].astype(np.float32)
        dense2_b = mw["dense2"]["dense2"]["bias:0"][:].astype(np.float32)

    initializers = [
        numpy_helper.from_array(conv1_w, name="conv1_w"),
        numpy_helper.from_array(conv1_b, name="conv1_b"),
        numpy_helper.from_array(conv2_w, name="conv2_w"),
        numpy_helper.from_array(conv2_b, name="conv2_b"),
        numpy_helper.from_array(np.array([-1, 50, 640], dtype=np.int64), name="shape_50_640"),
        numpy_helper.from_array(dense1_w, name="dense1_w"),
        numpy_helper.from_array(dense1_b, name="dense1_b"),
        numpy_helper.from_array(lstm1_w, name="lstm1_w"),
        numpy_helper.from_array(lstm1_r, name="lstm1_r"),
        numpy_helper.from_array(lstm1_b, name="lstm1_b"),
        numpy_helper.from_array(np.array([50, -1, 256], dtype=np.int64), name="shape_50_n_256"),
        numpy_helper.from_array(lstm2_w, name="lstm2_w"),
        numpy_helper.from_array(lstm2_r, name="lstm2_r"),
        numpy_helper.from_array(lstm2_b, name="lstm2_b"),
        numpy_helper.from_array(np.array([-1, 50, 128], dtype=np.int64), name="shape_n_50_128"),
        numpy_helper.from_array(dense2_w, name="dense2_w"),
        numpy_helper.from_array(dense2_b, name="dense2_b"),
    ]

    nodes = [
        # NHWC [N, 200, 40, 1] -> NCHW [N, 1, 200, 40]
        helper.make_node("Transpose", ["input_data"], ["x_nchw"], perm=[0, 3, 1, 2]),
        # Conv1 + ReLU + MaxPool1 -> [N, 32, 100, 20]
        helper.make_node(
            "Conv",
            ["x_nchw", "conv1_w", "conv1_b"],
            ["conv1_out"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Relu", ["conv1_out"], ["conv1_relu"]),
        helper.make_node(
            "MaxPool",
            ["conv1_relu"],
            ["pool1_out"],
            kernel_shape=[2, 2],
            strides=[2, 2],
        ),
        # Conv2 + ReLU + MaxPool2 -> [N, 64, 50, 10]
        helper.make_node(
            "Conv",
            ["pool1_out", "conv2_w", "conv2_b"],
            ["conv2_out"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Relu", ["conv2_out"], ["conv2_relu"]),
        helper.make_node(
            "MaxPool",
            ["conv2_relu"],
            ["pool2_out"],
            kernel_shape=[2, 2],
            strides=[2, 2],
        ),
        # NCHW [N, 64, 50, 10] -> NHWC [N, 50, 10, 64] -> Reshape [N, 50, 640]
        helper.make_node("Transpose", ["pool2_out"], ["pool2_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["pool2_nhwc", "shape_50_640"], ["reshaped"]),
        # Dense1 + ReLU -> [N, 50, 64]
        helper.make_node("MatMul", ["reshaped", "dense1_w"], ["dense1_mm"]),
        helper.make_node("Add", ["dense1_mm", "dense1_b"], ["dense1_add"]),
        helper.make_node("Relu", ["dense1_add"], ["dense1_out"]),
        # [N, 50, 64] -> [50, N, 64] for ONNX LSTM
        helper.make_node("Transpose", ["dense1_out"], ["lstm1_in"], perm=[1, 0, 2]),
        # Bidirectional LSTM 1 -> Y: [50, 2, N, 128]
        helper.make_node(
            "LSTM",
            ["lstm1_in", "lstm1_w", "lstm1_r", "lstm1_b"],
            ["lstm1_y"],
            direction="bidirectional",
            hidden_size=128,
        ),
        # [50, 2, N, 128] -> [50, N, 2, 128] -> [50, N, 256]
        helper.make_node("Transpose", ["lstm1_y"], ["lstm1_y_t"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["lstm1_y_t", "shape_50_n_256"], ["lstm2_in"]),
        # Bidirectional LSTM 2 -> Y: [50, 2, N, 64]
        helper.make_node(
            "LSTM",
            ["lstm2_in", "lstm2_w", "lstm2_r", "lstm2_b"],
            ["lstm2_y"],
            direction="bidirectional",
            hidden_size=64,
        ),
        # [50, 2, N, 64] -> [N, 50, 2, 64] -> [N, 50, 128]
        helper.make_node("Transpose", ["lstm2_y"], ["lstm2_y_t"], perm=[2, 0, 1, 3]),
        helper.make_node("Reshape", ["lstm2_y_t", "shape_n_50_128"], ["lstm2_out"]),
        # Dense2 + Softmax -> [N, 50, 30]
        helper.make_node("MatMul", ["lstm2_out", "dense2_w"], ["dense2_mm"]),
        helper.make_node("Add", ["dense2_mm", "dense2_b"], ["dense2_logits"]),
        helper.make_node("Softmax", ["dense2_logits"], ["output"], axis=-1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="captcha_onnx_crnn",
        inputs=[
            helper.make_tensor_value_info("input_data", TensorProto.FLOAT, ["batch", 200, 40, 1])
        ],
        outputs=[
            helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 50, 30])
        ],
        initializer=initializers,
    )

    model = helper.make_model(
        graph,
        producer_name="captcha-onnx",
        opset_imports=[helper.make_opsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    print(f"Saved ONNX model to {output_path} ({output_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Keras CRNN .h5 model to ONNX.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("final.captcha.20220911.10_000.h5"),
        help="Path to input Keras .h5 model file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/captcha_onnx/models/default.onnx"),
        help="Path to output .onnx model file.",
    )
    args = parser.parse_args()
    convert_h5_to_onnx(args.input, args.output)


if __name__ == "__main__":
    main()
