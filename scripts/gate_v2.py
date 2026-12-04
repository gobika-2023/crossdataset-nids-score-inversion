"""Step 3 gate: shape/grad, prior-mass check, permutation test, speed.  python -m scripts.gate_v2"""
import time, torch
from src.models.relation_v2 import SRSSNetV2
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = SRSSNetV2().to(dev)
print("params", sum(p.numel() for p in m.parameters()))
R = m.layers[0].relation().detach()
unrelated = (m.layers[0].log_prior < -5)
print(f"relation mass on unrelated features: {(R*unrelated).sum(1).mean():.4f}  (v1 was 0.707)")
x = torch.randn(256, 43, device=dev); y = torch.randint(0, 2, (256,), device=dev)
loss = torch.nn.functional.cross_entropy(m(x), y); loss.backward()
bad = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
print("loss", float(loss), "bad grads:", bad)
# order-invariance: permuting features AND the model's feature identities must not matter -> check
# that without a recurrence the output only depends on (value, identity) pairs
m.eval(); perm = torch.randperm(43, device=dev)
with torch.no_grad():
    a = m(x)
    mp = SRSSNetV2().to(dev); mp.load_state_dict(m.state_dict())
    mp.feature_embedding.data = m.feature_embedding.data[perm]
    for l in mp.layers:
        l.log_prior.data = l.log_prior.data[perm][:, perm]; l.residual.data = l.residual.data[perm][:, perm]
    b = mp(x[:, perm])
print("permutation-equivariance max |diff|:", float((a - b).abs().max()))
xb = torch.randn(4096, 43, device=dev); opt = torch.optim.AdamW(m.parameters(), 1e-3); m.train()
for i in range(23):
    if i == 3: 
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.time()
    opt.zero_grad(); torch.nn.functional.cross_entropy(m(xb), torch.randint(0, 2, (4096,), device=dev)).backward(); opt.step()
if dev.type == "cuda": torch.cuda.synchronize()
print(f"{(time.time()-t)/20*1000:.1f} ms/step (batch 4096)")
