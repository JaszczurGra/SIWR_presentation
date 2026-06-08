"""Global localization: the robot starts with a uniform belief (no idea where it
is) and localises itself as it drives, using only odometry and range scans.

Two scenes:
* office          -- a realistic, asymmetric map; the belief snaps to the true
                     pose almost immediately (a good sensor is very informative).
* symmetric corridor -- repeated, *exactly* mirror-symmetric features keep the
                     belief genuinely *multi-modal* (several equal hypotheses at
                     once) for the whole run: every pose has an indistinguishable
                     mirror twin, so the tie never breaks. This is the iconic
                     advantage over unimodal (Kalman) filters (Fig. 2). See
                     demo_symmetry.py for how a single notch *does* break it.

Outputs results/global_localization.gif, results/global_error.png,
        results/global_multimodal.gif and results/global_multimodal.png.
"""

import numpy as np

import _common as C
from markov_loc import office_map


def main():
    C.set_subdir("global")
    # -- scene 1: office, fast convergence -------------------------------------
    m = office_map(0.15)
    rng = np.random.default_rng(3)
    tape, offs = C.record_tape(m, start_pose=(2.0, 2.2, 0.0), n_steps=18, rng=rng)
    exp = m.precompute_expected_distances(C.NTH, C.MAXR)
    frames = C.run_filter(m, tape, exp, filt=None)
    C.animate(m, tape, offs, [("belief  Bel(x, y)", frames)],
              C.out("global_localization.gif"),
              world_title="biuro  -  lokalizacja globalna")
    C.error_plot([("lokalizacja Markowa", frames)], C.out("global_error.png"),
                 "Lokalizacja globalna z rozkładu jednostajnego (biuro)")
    print("[office]   final err=%.2f m  H=%.2f" % (frames[-1]["err"], frames[-1]["entropy"]))

    # # -- scene 2: symmetric corridor, sustained multi-modality -----------------
    # mc = symmetric_corridor(0.15)
    # rng = np.random.default_rng(0)
    # # start OFF the symmetry axis (x=6); the mirror image of x=4 is x=8, a
    # # distinct location, so the belief shows two equally-likely, well-separated
    # # hypotheses -- and because the corridor is now *exactly* symmetric the tie
    # # never breaks (see demo_symmetry.py for the notch that does break it).
    # tape_c, offs_c = C.record_tape(mc, start_pose=(4.0, 2.0, 0.0), n_steps=18, rng=rng)
    # exp_c = mc.precompute_expected_distances(C.NTH, C.MAXR)
    # frames_c = C.run_filter(mc, tape_c, exp_c, filt=None)
    # C.animate(mc, tape_c, offs_c, [("belief  Bel(x, y)", frames_c)],
    #           C.out("global_multimodal.gif"),
    #           world_title="korytarz symetryczny  -  niejednoznaczność pozostaje wielomodalna")
    # # a still of an early multi-modal frame (the Fig.-2 picture)
    # import matplotlib.pyplot as plt
    # k = 0
    # fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.1))
    # C.viz.plot_world(a, mc, true_pose=tape_c[k]["true_pose"], scan=tape_c[k]["scan"],
    #                  beam_offsets=offs_c, n_theta=C.NTH, max_range=C.MAXR,
    #                  title="korytarz symetryczny (krok %d)" % k)
    # C.viz.plot_belief(b, mc, frames_c[k]["marg"], est_pose=frames_c[k]["est_pose"],
    #                   true_pose=tape_c[k]["true_pose"],
    #                   title="belief wielomodalny\nH=%.2f" % frames_c[k]["entropy"])
    # fig.suptitle("Belief wielomodalny: kilka symetrycznych hipotez naraz")
    # fig.tight_layout(); fig.savefig(C.out("global_multimodal.png"), dpi=120); plt.close(fig)
    # print("[corridor] step0 H=%.2f -> final H=%.2f" % (frames_c[0]["entropy"], frames_c[-1]["entropy"]))
    # print("wrote", C.out("global_multimodal.png"))


if __name__ == "__main__":
    main()
