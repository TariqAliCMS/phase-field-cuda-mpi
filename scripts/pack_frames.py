import glob, os, sys
import numpy as np
run, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for fp in sorted(glob.glob(os.path.join(run, "phi_*.dat"))):
    step = os.path.basename(fp)[4:-4]
    dst = os.path.join(out, "frame_%s.npz" % step)
    if os.path.exists(dst):
        continue
    phi = np.loadtxt(fp, dtype=np.float32)
    c = np.loadtxt(os.path.join(run, "c_%s.dat" % step), dtype=np.float32)
    np.savez_compressed(dst + ".tmp.npz", phi=phi.astype(np.float16), c=c.astype(np.float16), step=int(step))
    os.rename(dst + ".tmp.npz", dst)
    print(step, flush=True)
