import torch

from refract.edit import Kernel, project_out
from refract.utils import orthonormal_rows


def test_project_out_removes_span_all_layouts():
    torch.manual_seed(0)
    H = 16
    R = orthonormal_rows(torch.randn(2, H))
    # (H, in) axis 0 ; (in, H) axis 1 ; fused (E, H, I) axis 1 ; fused (E, I, H) axis 2 ; bias (H,)
    cases = [(torch.randn(H, 7), 0, None), (torch.randn(7, H), 1, None), (torch.randn(3, H, 5), 1, 0),
             (torch.randn(3, 5, H), 2, 0), (torch.randn(H), 0, None)]
    for W, axis, ex in cases:
        W2 = project_out(W, axis, R, 1.0, ex)
        resid = torch.tensordot(R, W2, dims=([1], [axis])) if W.ndim > 1 else R @ W2
        assert resid.abs().max() < 1e-5, (W.shape, axis)
        # orthogonal complement untouched
        Q = orthonormal_rows(torch.randn(H, H))
        P = torch.eye(H) - R.T @ R
        a = torch.tensordot(P, W, dims=([1], [axis])) if W.ndim > 1 else P @ W
        b = torch.tensordot(P, W2, dims=([1], [axis])) if W.ndim > 1 else P @ W2
        assert torch.allclose(a, b, atol=1e-5)


def test_norm_preserve_keeps_column_norms_and_orthogonality():
    torch.manual_seed(1)
    H = 12
    R = orthonormal_rows(torch.randn(1, H))
    W = torch.randn(H, 9)
    W2 = project_out(W, 0, R, 1.0, None, norm_preserve=True)
    assert torch.allclose(W.norm(dim=0), W2.norm(dim=0), atol=1e-5)
    assert (R @ W2).abs().max() < 1e-5


def test_per_expert_strength():
    torch.manual_seed(2)
    H = 8
    R = orthonormal_rows(torch.randn(1, H))
    W = torch.randn(3, H, 4)
    lam = torch.tensor([1.0, 0.0, 0.5])
    W2 = project_out(W, 1, R, lam, 0)
    assert (R @ W2[0]).abs().max() < 1e-5
    assert torch.allclose(W2[1], W[1])
    assert torch.allclose(R @ W2[2], 0.5 * (R @ W[2]), atol=1e-5)


def test_kernel_shape():
    k = Kernel(1.2, 10, 0.4, 5)
    assert k(10) == 1.2 and abs(k(15) - 0.4) < 1e-9 and k(16) == 0.0 and abs(k(7.5) - 0.8) < 1e-9
    assert Kernel.uniform(0.7)(1000) == 0.7
