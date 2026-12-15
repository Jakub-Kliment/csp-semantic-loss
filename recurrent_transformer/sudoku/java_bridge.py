"""Py4J client for SudokuLossServer.

Mirrors ConsFormer/consformer/java_bridge.py. The Sudoku constraint graph
(27 AllDifferent over 81 IntVar(0..8)) is fixed, so the wire format is just
the marginals — no per-instance metadata."""
import os
import numpy as np
from py4j.java_gateway import JavaGateway, GatewayParameters


class JavaSudokuBridge:
    """Singleton holding the Py4J gateway. Port from JAVA_GATEWAY_PORT (default 25333)."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            port = int(os.environ.get('JAVA_GATEWAY_PORT', '25333'))
            cls._instance.gateway = JavaGateway(gateway_parameters=GatewayParameters(
                address='127.0.0.1', port=port, auto_convert=True))
            cls._instance.bridge = cls._instance.gateway.entry_point
        return cls._instance

    def compute_batch(self, marginals_float64):
        """Compute Sudoku semantic loss + gradients for a batch.

        Args:
            marginals_float64: (batch, 81, 9) float64 ndarray.

        Returns:
            losses:    (batch,) float64
            gradients: (batch, 81, 9) float64
        """
        batch = marginals_float64.shape[0]
        assert marginals_float64.shape == (batch, 81, 9), marginals_float64.shape

        flat_bytes = np.ascontiguousarray(marginals_float64, dtype=np.float64).tobytes()
        res_bytes = self.bridge.computeBatch(flat_bytes)

        instance_size = 1 + 81 * 9
        res = np.frombuffer(res_bytes, dtype=np.float64).reshape(batch, instance_size)
        return res[:, 0], res[:, 1:].reshape(batch, 81, 9)


def get_java_bridge():
    return JavaSudokuBridge()
