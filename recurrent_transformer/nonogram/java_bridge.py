"""Py4J client for NonogramLossServer."""
import os
import numpy as np
from py4j.java_gateway import JavaGateway, GatewayParameters


class JavaNonogramBridge:
    """Singleton holding the Py4J gateway. Port from JAVA_GATEWAY_PORT (default 25333).

    Use a separate process / port per (boardDim, maxNumPerHint) configuration."""

    _instance = None

    def __new__(cls, board_dim):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            port = int(os.environ.get('JAVA_GATEWAY_PORT', '25333'))
            cls._instance.gateway = JavaGateway(gateway_parameters=GatewayParameters(
                address='127.0.0.1', port=port, auto_convert=True))
            cls._instance.bridge = cls._instance.gateway.entry_point
            cls._instance.board_dim = board_dim
        elif cls._instance.board_dim != board_dim:
            raise RuntimeError(
                f"JavaNonogramBridge already bound to board_dim={cls._instance.board_dim}; "
                f"cannot rebind to {board_dim}")
        return cls._instance

    def compute_batch(self, clues_int32, marginals_float64):
        """Compute Nonogram semantic loss + gradients for a batch.

        Args:
            clues_int32: (batch, 2*board_dim, max_num_per_hint) int32 ndarray.
                First board_dim entries along axis 1 are top (column) clues,
                next board_dim entries are left (row) clues. Zero-padded per clue.
            marginals_float64: (batch, board_dim**2, 2) float64 ndarray, row-major cell order.
                Inner axis: [P(cell=0), P(cell=1)].

        Returns:
            losses:    (batch,) float64
            gradients: (batch, board_dim**2, 2) float64
        """
        bd = self.board_dim
        batch = marginals_float64.shape[0]
        assert clues_int32.shape == (batch, 2 * bd, clues_int32.shape[-1]), clues_int32.shape
        assert marginals_float64.shape == (batch, bd * bd, 2), marginals_float64.shape

        clues_bytes = np.ascontiguousarray(clues_int32, dtype=np.int32).tobytes()
        margs_bytes = np.ascontiguousarray(marginals_float64, dtype=np.float64).tobytes()

        res_bytes = self.bridge.computeBatch(clues_bytes, margs_bytes)

        instance_size = 1 + bd * bd * 2
        res = np.frombuffer(res_bytes, dtype=np.float64).reshape(batch, instance_size)
        losses = res[:, 0]
        grads = res[:, 1:].reshape(batch, bd * bd, 2)
        return losses, grads


def get_java_bridge(board_dim):
    return JavaNonogramBridge(board_dim)
