import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def show(tag, vals, mode):
    t = Tensor(vals)
    y = t.pad((2, 2), mode=mode)
    y.sum().backward()
    ys = " ".join(f"{float(v):.6f}" for v in y.tolist())
    gs = " ".join(f"{float(v):.6f}" for v in t.grad.tolist())
    print(tag, "y", ys, "g", gs, "dtype", y.dtype, "n", len(vals))

if __name__ == "__main__":
    show("wide-reflect", [1.0, 2.0, 3.0, 4.0], "reflect")
    show("wide-copy", [1.0, 2.0, 3.0, 4.0], "replicate")
    show("wide-fold", [1.0, 2.0, 3.0, 4.0], "constant")
    show("short-reflect", [1.0, 2.0, 3.0], "reflect")
    show("short-fold", [1.0, 2.0, 3.0], "constant")
