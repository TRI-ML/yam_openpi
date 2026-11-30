"""Print the two `quality_embed` row norms and their cosine for a tag-in-front checkpoint (Matt's check: rows ~1.0 / 1.4, cosine ~0;
rows still at zero mean the tag never matched the prompt prefix). Usage: python scripts/quality_embed_norms.py <ckpt>/params [...]"""
import sys

import numpy as np

import openpi.models.model as _model


def main():
    for path in sys.argv[1:]:
        params = _model.restore_params(path, restore_type=np.ndarray)
        w = params.get("quality_embed")
        if w is None:
            print(f"{path}: no quality_embed (not a tag-in-front checkpoint)")
            continue
        w = np.asarray(w, dtype=np.float64)
        n0, n1 = np.linalg.norm(w[0]), np.linalg.norm(w[1])
        cos = float(w[0] @ w[1] / (n0 * n1)) if n0 > 0 and n1 > 0 else float("nan")
        flag = "  <-- rows at zero: the token never fired" if max(n0, n1) < 1e-6 else ""
        print(f"{path}: |success|={n0:.3f} |failure|={n1:.3f} cosine={cos:.3f}{flag}")


if __name__ == "__main__":
    main()
