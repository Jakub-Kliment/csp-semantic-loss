"""Semantic loss criterion for Nonograms via the Java/Py4J bridge."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from java_bridge import get_java_bridge


class NonogramSemanticLossFunction(torch.autograd.Function):
    """Run semantic loss on the Java side; expose loss & gradient through autograd.

    forward inputs:
        probs_rowmajor: (batch, board_dim**2, 2) float tensor, row-major cell order,
                       softmax of the model's logits restricted to the binary output.
        clues_int:     (batch, 2*board_dim, max_num_per_hint) int tensor (CPU; will be cast to int32).
        bridge:        JavaNonogramBridge.

    returns: (batch,) tensor of per-instance losses.
    """

    @staticmethod
    def forward(ctx, probs_rowmajor, clues_int, bridge):
        m_np = probs_rowmajor.detach().cpu().numpy()
        c_np = clues_int.detach().cpu().numpy().astype('int32', copy=False)
        batch_losses, batch_grads = bridge.compute_batch(c_np, m_np)
        # np.frombuffer arrays are read-only; copy them before torch wraps them.
        grad_tensor = torch.from_numpy(batch_grads.copy()).to(
            device=probs_rowmajor.device, dtype=probs_rowmajor.dtype)
        loss_tensor = torch.from_numpy(batch_losses.copy()).to(
            device=probs_rowmajor.device, dtype=probs_rowmajor.dtype)
        ctx.save_for_backward(grad_tensor)
        return loss_tensor

    @staticmethod
    def backward(ctx, grad_output):
        saved_grads, = ctx.saved_tensors
        # AbstractConstraint.gradients() clamps wc to 1e-10 when a constraint is infeasible,
        # which can produce gradient magnitudes up to ~1e10. Clamp here so backward through
        # softmax doesn't saturate logits and produce NaN on subsequent forwards.
        saved_grads = saved_grads.clamp(min=-1e3, max=1e3)
        # saved_grads: (batch, N, 2); grad_output: (batch,).
        return saved_grads * grad_output.view(-1, 1, 1), None, None


def extract_clues_from_idx(idx, board_dim, max_num_per_hint):
    """Pull the (top, left) clues per instance out of the per-cell input tensor.

    Recurrent Transformer's Nonogram dataset packs each cell as
    [top_clue_for_column || left_clue_for_row]. Cell ordering is COLUMN-MAJOR
    (cell index i = col*board_dim + row), per nonogram/dataset.py.

    Args:
        idx: (batch, board_dim**2, 2*max_num_per_hint) int tensor.

    Returns:
        (batch, 2*board_dim, max_num_per_hint) int tensor — top clues then left clues.
    """
    b = idx.shape[0]
    h = max_num_per_hint
    # First h entries on the last axis are the top clue at that cell's column.
    # Cells at (col=c, row=0) live at index c*board_dim → grab those for top clues.
    top_indices = torch.arange(board_dim, device=idx.device) * board_dim  # (board_dim,)
    top = idx[:, top_indices, :h]  # (b, board_dim, h)
    # Last h entries are the left clue at that cell's row.
    # Cells at (col=0, row=r) live at index r → grab those for left clues.
    left = idx[:, :board_dim, h:]  # (b, board_dim, h)
    return torch.cat([top, left], dim=1)  # (b, 2*board_dim, h)


def colmajor_to_rowmajor(t, board_dim):
    """Reorder a (batch, board_dim**2, K) tensor from column-major to row-major cell order."""
    b, n, k = t.shape
    return t.view(b, board_dim, board_dim, k).transpose(1, 2).reshape(b, n, k)


class CustomNonogramLossJava(nn.Module):
    """Semantic loss scaled by lmbda and reduced over the batch (mean or sum).
    Added to cross-entropy, or replaces it with --skip_ce."""

    def __init__(self, board_dim, max_num_per_hint, lmbda=1.0, reduction='mean'):
        super().__init__()
        self.board_dim = board_dim
        self.max_num_per_hint = max_num_per_hint
        self.lmbda = lmbda
        assert reduction in ('mean', 'sum'), reduction
        self.reduction = reduction
        self.bridge = get_java_bridge(board_dim)

    def forward(self, logits, idx):
        """
        logits: (batch, board_dim**2, 2) — model output, column-major cell order.
        idx:    (batch, board_dim**2, 2*max_num_per_hint) — model input (per-cell clue concat).
        """
        probs_col = F.softmax(logits, dim=-1)
        probs_row = colmajor_to_rowmajor(probs_col, self.board_dim).contiguous()
        clues = extract_clues_from_idx(idx, self.board_dim, self.max_num_per_hint)
        per_instance = NonogramSemanticLossFunction.apply(probs_row, clues, self.bridge)
        # Java returns +inf when a row or column is infeasible under the current marginals
        # (weighted count 0); replace it with a large finite number so the loss stays finite.
        per_instance = torch.where(
            torch.isinf(per_instance),
            torch.full_like(per_instance, 1e6),
            per_instance,
        )
        reduced = per_instance.mean() if self.reduction == 'mean' else per_instance.sum()
        return self.lmbda * reduced
