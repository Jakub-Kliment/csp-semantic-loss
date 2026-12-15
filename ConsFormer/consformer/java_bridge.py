import os
import numpy as np
from py4j.java_gateway import JavaGateway, GatewayParameters

class JavaSudokuBridge:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(JavaSudokuBridge, cls).__new__(cls)
            port = int(os.environ.get('JAVA_GATEWAY_PORT', '25333'))
            cls._instance.gateway = JavaGateway(gateway_parameters=GatewayParameters(address='127.0.0.1', port=port, auto_convert=True))
            cls._instance.bridge = cls._instance.gateway.entry_point
        return cls._instance

    def compute_batch(self, batch_marginals):
        """
        Sends the marginals to SudokuLossServer as raw bytes and returns its losses and gradients.
        batch_marginals: (Batch x 81 x 9) Numpy array
        Returns: losses (Batch), gradients (Batch x 81 x 9)
        """
        flat_bytes = batch_marginals.astype(np.float64).tobytes()
        
        res_bytes = self.bridge.computeBatch(flat_bytes)
        
        batch_size = batch_marginals.shape[0]
        instance_res_size = 1 + 81 * 9
        
        res = np.frombuffer(res_bytes, dtype=np.float64).reshape(batch_size, instance_res_size)
        
        losses = res[:, 0]
        gradients = res[:, 1:].reshape(batch_size, 81, 9)
        
        return losses, gradients

def get_java_bridge():
    return JavaSudokuBridge()
