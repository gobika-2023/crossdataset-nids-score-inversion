"""Patches scripts/train_full_unsw.py: replaces the 3 per-sample DataLoaders with in-RAM batch slicing.
   python scripts/patch_fast_loader.py        (backup saved as scripts/train_full_unsw.py.bak)"""
import re, shutil, sys
p = "scripts/train_full_unsw.py"; src = open(p).read()
pat = re.compile(r"train_loader = DataLoader\(.*?test_loader = DataLoader\(\s*test_ds,\s*shuffle=False,\s*\*\*loader_kwargs,\s*\)", re.S)
if not pat.search(src): sys.exit("pattern not found - nothing changed")
new = '''class FastLoader:
    """Whole split in RAM as tensors; batches by slicing (no per-sample Python calls)."""
    def __init__(self, ds, batch_size, shuffle):
        self.dataset = ds
        self.X = torch.from_numpy(np.ascontiguousarray(ds.X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(ds.y)).long()
        self.bs, self.shuffle = batch_size, shuffle
    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs
    def __iter__(self):
        idx = torch.randperm(len(self.y)) if self.shuffle else torch.arange(len(self.y))
        for i in range(0, len(idx), self.bs):
            j = idx[i:i + self.bs]
            yield self.X[j], self.y[j]

train_loader = FastLoader(train_ds, BATCH_SIZE, True)
val_loader = FastLoader(val_ds, BATCH_SIZE, False)
test_loader = FastLoader(test_ds, BATCH_SIZE, False)'''
shutil.copy(p, p + ".bak"); open(p, "w").write(pat.sub(lambda m: new, src, count=1)); print("patched OK; backup:", p + ".bak")
