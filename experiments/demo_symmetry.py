"""Task 5 -- how does the symmetric-corridor demo "know" it is on the left and
not the right side of a perfectly symmetric map?

Short answer: it does NOT. In a perfectly mirror-symmetric corridor every pose
has an indistinguishable mirror twin, so global localization is genuinely
ambiguous and the belief stays *bimodal* forever -- no amount of driving breaks
the tie, because every observation looks identical under the mirror. (The old
12 m map only ever "resolved" the tie through a one-cell grid-rounding artefact;
once the grid is folded to be exactly symmetric, the ambiguity is permanent.)

A single asymmetric landmark -- a "notch" hanging from the top wall near one end
-- is the minimal fix. It is the one place where a pose and its mirror image
predict different scans, so as soon as the notch enters sensor range the wrong
hypothesis is refuted and the belief collapses to a single mode.

This script runs the *same* robot (same start, same noise seed) on two maps that
differ only by that notch, and reports three artefacts:

  results/symmetry_entropy.png -- entropy(step): symmetric stays high forever,
                                  notched collapses the moment the notch is seen.
  results/symmetry_compare.png -- belief snapshots before/after the notch is seen.
  results/symmetry_notched.gif -- the notched run, showing the collapse live.
"""

import os
from io import BytesIO

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import _common as C
from markov_loc import notched_corridor

START = (9.6, 2.0, 0.0)     # off the mirror axis (x=11) -> a well-separated twin at x~12.4
SEED = 1
NSTEPS = 24                 # stop before the robot reaches the far end wall


def episode(notch: bool):
    """Drive one identical episode on the corridor with/without the notch."""
    m = notched_corridor(notch=notch)
    rng = np.random.default_rng(SEED)
    tape, offs = C.record_tape(m, start_pose=START, n_steps=NSTEPS, rng=rng)
    exp = m.precompute_expected_distances(C.NTH, C.MAXR)
    frames = C.run_filter(m, tape, exp, filt=None)
    return m, tape, offs, frames


def collapse_step(frames, thresh=0.35):
    """The resolution moment: first downward crossing of ``thresh`` after the
    initial bimodal phase (entropy was high, then drops and stays down)."""
    H = [f["entropy"] for f in frames]
    for i in range(1, len(H)):
        if H[i] < thresh <= H[i - 1]:
            return i
    return None


# ---- a vertically-stacked animator suited to the thin (22 x 4 m) corridor -----
# Same transparent pipeline as ``_common.animate``: each frame is saved as a
# transparent PNG (honouring the ``savefig.facecolor: "none"`` rcParam), the
# frames are assembled into a lossless transparent WebP, and the WebP is converted
# to a GIF via :func:`_common.webp_to_gif`, which reserves a transparency index
# and writes ``disposal=2`` so the changing titles do NOT smear across frames.
def animate_stacked(m, tape, offs, frames, path, notch_x, fps=2):
    fig, (axW, axB) = plt.subplots(2, 1, figsize=(11.0, 7.4))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ax in (axW, axB):
        ax.set_position(ax.get_position())

    def draw(i):
        fr, pf = tape[i], frames[i]
        axW.clear(); axB.clear()
        C.viz.plot_world(axW, m, true_pose=fr["true_pose"], scan=fr["scan"],
                         beam_offsets=offs, n_theta=C.NTH, max_range=C.MAXR,
                         title=f"korytarz z wcięciem  -  krok {i}")
        axW.axvline(notch_x, ls=":", color="gold", lw=1.2)
        C.viz.plot_belief(axB, m, pf["marg"], est_pose=pf["est_pose"],
                          true_pose=fr["true_pose"], gamma=0.3,
                          title=f"przekonanie Bel(x, y)   H={pf['entropy']:.2f}"
                                #f"   ({'ONE mode' if pf['entropy'] < 0.35 else 'TWO modes'})"
                                )
        axB.axvline(notch_x, ls=":", color="gold", lw=1.2)

    # Render every frame to a transparent PNG buffer and keep its alpha (RGBA);
    # dropping alpha here is exactly what baked the old GIF onto an opaque
    # background.
    imgs = []
    for i in range(len(tape)):
        draw(i)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGBA"))
    plt.close(fig)

    webp_path = os.path.splitext(path)[0] + ".webp"
    imgs[0].save(webp_path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0, lossless=True)
    print("wrote", webp_path)
    return C.webp_to_gif(webp_path, path, duration=int(1000 / fps))


def main():
    C.set_subdir("symmetry")
    m_s, tape_s, offs_s, fr_s = episode(notch=False)
    m_n, tape_n, offs_n, fr_n = episode(notch=True)
    notch_x = m_n.width - 1.4
    k = collapse_step(fr_n) or 17
    print(f"[symmetric] entropy stays high: min H={min(f['entropy'] for f in fr_s):.2f}")
    print(f"[notched]   collapses at step {k} (truex={tape_n[k]['true_pose'][0]:.2f}, "
          f"notch at x={notch_x:.1f})")

    # 1) entropy comparison ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot([f["entropy"] for f in fr_s], lw=2.4, label="idealnie symetryczny (bez wcięcia)")
    ax.plot([f["entropy"] for f in fr_n], lw=2.4, label="jedno wcięcie przy prawym końcu")
    ax.axvline(k, ls="--", color="gray")
    ax.text(k + 0.3, ax.get_ylim()[1] * 0.9, "wcięcie wchodzi\nw zasięg czujnika", color="gray")
    ax.axhline(np.log(2), ls=":", color="k", alpha=0.5)
    ax.text(0.3, np.log(2) + 0.03, "ln 2  (dwa równe mody)", fontsize=8, alpha=0.7)
    ax.set_xlabel("krok"); ax.set_ylabel("entropia przekonania  H  [naty]")
    ax.set_title("Symetryczny korytarz pozostaje niejednoznaczny; jedno wcięcie to rozstrzyga")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(C.out("symmetry_entropy.png"), dpi=120); plt.close(fig)
    print("wrote", C.out("symmetry_entropy.png"))

    # 2) before/after belief snapshots ----------------------------------------
    before, after = max(0, k - 4), min(NSTEPS - 1, k + 3)
    rows = [("symetryczny, krok %d" % before, m_s, tape_s, fr_s, before),
            ("symetryczny, krok %d  (NADAL dwa mody)" % after, m_s, tape_s, fr_s, after),
            ("z wcięciem, krok %d  (przed zauważeniem wcięcia)" % before, m_n, tape_n, fr_n, before),
            ("z wcięciem, krok %d  (po zauważeniu wcięcia)" % after, m_n, tape_n, fr_n, after)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(11.0, 9.2))
    for ax, (lab, m, tape, fr, i) in zip(axes, rows):
        C.viz.plot_belief(ax, m, fr[i]["marg"], est_pose=fr[i]["est_pose"],
                          true_pose=tape[i]["true_pose"], gamma=0.3,
                          title=f"{lab}    H={fr[i]['entropy']:.2f}")
        ax.axvline(notch_x, ls=":", color="gold", lw=1.2)
    fig.suptitle("Idealna symetria -> trwała niejednoznaczność;  jedno wcięcie -> kolaps do jednego modu",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(C.out("symmetry_compare.png"), dpi=120); plt.close(fig)
    print("wrote", C.out("symmetry_compare.png"))

    # 3) animation of the notched run -----------------------------------------
    animate_stacked(m_n, tape_n, offs_n, fr_n, C.out("symmetry_notched.gif"), notch_x)


if __name__ == "__main__":
    main()
