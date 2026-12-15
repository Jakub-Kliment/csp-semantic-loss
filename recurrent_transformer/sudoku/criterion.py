"""Semantic loss criterion for Sudoku via the Java/Py4J bridge."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from java_bridge import get_java_bridge


class SudokuSemanticLossFunction(torch.autograd.Function):
    """Run semantic loss on the Java side; expose loss & gradient through autograd.

    forward inputs:
        marginals: (batch, 81, 9) float tensor with rows summing to 1.
                   For given cells these should already be one-hot at the given digit.
        bridge:    JavaSudokuBridge.

    returns: (batch,) tensor of per-instance losses.
    """

    @staticmethod
    def forward(ctx, marginals, bridge):
        m_np = marginals.detach().cpu().numpy()
        batch_losses, batch_grads = bridge.compute_batch(m_np)
        grad_tensor = torch.from_numpy(batch_grads.copy()).to(
            device=marginals.device, dtype=marginals.dtype)
        loss_tensor = torch.from_numpy(batch_losses.copy()).to(
            device=marginals.device, dtype=marginals.dtype)
        ctx.save_for_backward(grad_tensor)
        return loss_tensor

    @staticmethod
    def backward(ctx, grad_output):
        saved_grads, = ctx.saved_tensors
        # AbstractConstraint.gradients() clamps wc to 1e-10 when a constraint is infeasible,
        # which can produce gradient magnitudes up to ~1e10. Clamp here so backward through
        # softmax doesn't saturate logits and produce NaN on subsequent forwards.
        saved_grads = saved_grads.clamp(min=-1e3, max=1e3)
        # saved_grads: (batch, 81, 9); grad_output: (batch,).
        return saved_grads * grad_output.view(-1, 1, 1), None


class CustomSudokuLossJava(nn.Module):
    """Semantic loss with given cells clamped to one-hot.

    Cell ordering: row-major, matching SudokuLossServer's vars[i*9+j] layout
    and the recurrent_transformer Sudoku dataset's (B, 81) cell ordering."""

    def __init__(self, lmbda=1.0, reduction='mean'):
        super().__init__()
        self.lmbda = lmbda
        assert reduction in ('mean', 'sum'), reduction
        self.reduction = reduction
        self.bridge = get_java_bridge()

    def forward(self, logits, idx):
        """
        logits: (batch, 81, 9) — model output.
        idx:    (batch, 81)    — input board, integers in {0..9}. 0 = blank, 1..9 = given digit.
        """
        probs = F.softmax(logits, dim=-1)  # (B, 81, 9)

        # Given cells are replaced by the one-hot of their digit (idx-1, 0-indexed). That one-hot
        # is a constant, so the semantic loss sends no gradient to the given cells.
        given_mask = (idx != 0)  # (B, 81), bool
        given_digits = (idx - 1).clamp(min=0)  # (B, 81), idx 0 (blank) maps to 0 safely; masked out below
        one_hot_given = F.one_hot(given_digits, num_classes=9).to(probs.dtype)  # (B, 81, 9)
        marginals = torch.where(given_mask.unsqueeze(-1), one_hot_given, probs)

        per_instance = SudokuSemanticLossFunction.apply(marginals, self.bridge)
        # Java returns +inf when a row/col/box is infeasible under the current marginals.
        per_instance = torch.where(
            torch.isinf(per_instance),
            torch.full_like(per_instance, 1e6),
            per_instance,
        )
        reduced = per_instance.mean() if self.reduction == 'mean' else per_instance.sum()
        return self.lmbda * reduced
