from typing import Callable, Iterable

import pennylane as qml
import torch


def angle_embedding_rx(features, wires: Iterable[int]):
    for idx, wire in enumerate(wires):
        qml.RX(features[idx], wires=wire)


def _single_qubit_block(rot_slice: torch.Tensor, wires: Iterable[int]) -> None:
    for i, wire in enumerate(wires):
        qml.RY(rot_slice[i, 0], wires=wire)
        qml.RZ(rot_slice[i, 1], wires=wire)


def cascade_layer(wires: Iterable[int], rot_slice: torch.Tensor, ent_angles: torch.Tensor) -> None:
    _single_qubit_block(rot_slice, wires)
    wire_list = list(wires)
    n = len(wire_list)
    if n < 2:
        return
    for i in range(n):
        qml.CRX(ent_angles[i], wires=[wire_list[i], wire_list[(i + 1) % n]])


def cross_mesh_layer(wires: Iterable[int], rot_slice: torch.Tensor, ent_matrix: torch.Tensor) -> None:
    _single_qubit_block(rot_slice, wires)
    wire_list = list(wires)
    n = len(wire_list)
    for i in range(n):
        for j in range(i + 1, n):
            angle = ent_matrix[i, j]
            qml.CRZ(angle, wires=[wire_list[i], wire_list[j]])


def alternate_layer(wires: Iterable[int], rot_slice: torch.Tensor, phase_angles: torch.Tensor, layer_idx: int) -> None:
    _single_qubit_block(rot_slice, wires)
    wire_list = list(wires)
    start = layer_idx % 2
    for i in range(start, len(wire_list) - 1, 2):
        qml.CNOT(wires=[wire_list[i], wire_list[i + 1]])
    for i, w in enumerate(wire_list):
        qml.RZ(phase_angles[i], wires=w)


def build_circuit(topology: str, n_qubits: int, n_layers: int) -> Callable:
    wires = list(range(n_qubits))

    def circuit(weights_rot, weights_ent, features):
        angle_embedding_rx(features, wires=wires)
        for l in range(n_layers):
            if topology == "cascade":
                cascade_layer(wires, weights_rot[l], weights_ent[l])
            elif topology == "cross_mesh":
                cross_mesh_layer(wires, weights_rot[l], weights_ent[l])
            else:
                alternate_layer(wires, weights_rot[l], weights_ent[l], l)
        return [qml.expval(qml.PauliZ(w)) for w in wires]

    return circuit


def make_qnode(n_qubits: int, n_layers: int, topology: str, interface: str = "torch"):
    dev = qml.device("default.qubit", wires=n_qubits, shots=None)
    circuit = build_circuit(topology, n_qubits, n_layers)
    qnode = qml.QNode(circuit, dev, interface=interface, diff_method="backprop")
    return qnode
