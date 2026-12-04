"""Step 1: find why SRSS is ~100x slower than the MLP. Run from ~/Documents/semantic_ids:
   python -m scripts.diag_speed
"""
import time, torch
from src.models.classifier import SRSSNet
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU ONLY")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = SRSSNet(dim=64, depth=2, dropout=0.0).to(dev)
opt = torch.optim.AdamW(m.parameters(), 1e-3)
x = torch.randn(4096, 43, device=dev); y = torch.randint(0, 2, (4096,), device=dev)
for _ in range(3):
    opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); opt.step()
if dev.type == "cuda": torch.cuda.synchronize()
t = time.time(); n = 20
for _ in range(n):
    opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); opt.step()
if dev.type == "cuda": torch.cuda.synchronize()
s = (time.time() - t) / n
print(f"{s*1000:.1f} ms/step  -> epoch (434 steps UNSW) ~ {s*434/60:.1f} min, (825 CICIDS) ~ {s*825/60:.1f} min")
