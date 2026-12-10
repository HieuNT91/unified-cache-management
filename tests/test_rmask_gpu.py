"""RMASK (attention.rmask_plan / rmask_attention) against a float32 dense reference of its definition; needs CUDA."""
import unittest
import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class RmaskTests(unittest.TestCase):
    def test_matches_reference(self):
        from ucm.sparse.prophetkv.attention import rmask_plan, rmask_attention
        torch.manual_seed(0)
        dev, H, Hkv, D = 'cuda', 8, 2, 64
        bounds = [0, 128, 320, 384, 640, 704, 1024]  # chunk 0 = [0, 128), four reused chunks, suffix [704, 1024)
        ctx, n = bounds[-2], bounds[-1]
        recomputed = torch.tensor(sorted({130, 131, 200, 319, 320, 321, 350, 383, 384, 385, 500, 639, 640, 690}))
        positions = torch.cat((recomputed, torch.arange(ctx, n))).to(dev)  # one step: recomputed rows + suffix
        q = torch.randn(len(positions), H, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(n, Hkv, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n, Hkv, D, device=dev, dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        plan = rmask_plan(positions, bounds, recomputed, len(k))
        rmask_attention(q, k, v, plan, D ** -.5, out)
        rec = set(recomputed.tolist())
        for i, p in enumerate(positions.tolist()):
            if p >= ctx:
                self.assertTrue(bool((out[i] == 0).all()))  # suffix rows are left to the question mask
                continue
            c = max(j for j, x in enumerate(bounds) if x <= p)
            keys = [j for j in range(n) if j < bounds[1] or (j in rec and j < bounds[c]) or bounds[c] <= j <= p]
            kk = k[keys].float().repeat_interleave(H // Hkv, 1); vv = v[keys].float().repeat_interleave(H // Hkv, 1)
            w = (torch.einsum('hd,khd->hk', q[i].float(), kk) * D ** -.5).softmax(-1)
            ref = torch.einsum('hk,khd->hd', w, vv)
            torch.testing.assert_close(out[i].float(), ref, atol=2e-2, rtol=2e-2, msg=f'position {p}')


if __name__ == '__main__':
    unittest.main()
