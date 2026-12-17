# G1 UTTER Assembly

A MuJoCo model of the IKEA UTTER children's table whose four legs **screw into the tabletop**, plus a helical (screw) coupling that makes the thread catch, advance and seat in simulation. It is the starting point for humanoid furniture assembly in simulation (a Unitree G1 with a dexterous hand), in the setting of the IROS 2026 Humanoid IKEA Assembly Challenge.

![helical coupling demo](media/helical_demo.gif)

Full-resolution video: [`media/helical_demo.mp4`](media/helical_demo.mp4)

In the demo a floating "hand" lowers each leg onto a corner socket. When the thread catches, the hand lets go and a speed-limited torque about the socket axis screws the leg in. Pushing alone does not insert a leg: it has to be turned. At the end the whole table is lifted by one leg to check that the joints carry the load.

| | leg 0 | leg 1 | leg 2 | leg 3 |
|---|---|---|---|---|
| thread caught | yes | yes | yes | yes |
| axis offset at catch | 0.16 mm | 0.04 mm | 0.09 mm | 0.10 mm |
| turns to seat | 4.34 | 4.34 | 4.34 | 4.34 |
| twist time (1 turn/s) | 4.96 s | 4.96 s | 4.96 s | 4.96 s |
| still seated when the table is lifted by leg 0 | yes | yes | yes | yes |

Numbers come from `media/helical_demo_log.json`. Under the lift load the leg sags about 0.6 mm along the axis.

## Status

- [x] Procedural UTTER table: free tabletop, four free legs, threaded sockets (`g1_utter/asset.py`)
- [x] Helical coupling with catch, advance, seat and release (`g1_utter/helical.py`, MuJoCo CPU)
- [x] Scripted check with a floating hand (`scripts/demo_helical.py`)
- [ ] Batched environment on MuJoCo Warp (mjlab-style)
- [ ] Unitree G1 with a dexterous hand (Sharpa) in the scene
- [ ] Tasks: pick leg, insert, twist to tighten, flip the table

## Quick start

```bash
pip install -r requirements.txt          # mujoco, numpy, pillow; ffmpeg must be on PATH for the video
python -m g1_utter.asset                 # regenerate assets/utter/utter.xml and meshes
python scripts/demo_helical.py           # writes media/helical_demo.mp4 and media/helical_demo_log.json
```

To look at the model interactively: `python -m mujoco.viewer --mjcf assets/utter/scene.xml`.

## The table model

No public 3D model of UTTER exists, so the table is built from primitives and a few generated meshes.

| Item | Value | Source |
|---|---|---|
| Overall size | 58 × 42 × 43 cm | IKEA product page |
| Mass | 1.6 kg total (top 1.0 kg, legs 0.15 kg each) | total from IKEA; the split is estimated |
| Material | reinforced polypropylene | IKEA product page |
| Legs | 38.4 cm long, tapered from 3.6 cm to 2.4 cm diameter | estimated from the assembly instructions and challenge-dataset camera frames |
| Thread | 29 mm diameter, 4.5 mm pitch, 20 mm travel (about 4.4 turns), right-hand | estimated from the assembly instructions (about five visible turns) |
| Underside | 3.5 cm rim, X ribs, 5.2 cm corner bosses | estimated from challenge-dataset camera frames |

Frames (see the docstring in `g1_utter/asset.py`):

- `top`: origin at the centre of the table surface, +z is the surface normal. Rim, ribs and bosses hang below. In `scene.xml` the top starts upside down on the floor, as in the challenge.
- `socket{k}`: one child body of the top per corner, at the socket mouth, +z pointing into the socket.
- `leg{k}`: origin at the foot, +z toward the threaded stub. The site `leg{k}_tip` marks the stub tip.

Collision geometry is all convex: the socket wall is a ring of 16 boxes with 1 mm radial clearance around the stub. Each leg shaft is a convex truncated cone. The visible thread ridges are visual-only meshes.

## Helical coupling

Threads are not resolved by contact. The coupling works in three steps:

1. **Free.** The leg is a free body and touches the socket only through contact.
2. **Catch.** The thread catches when three conditions hold together:
   - the stub tip is 0–4 mm inside the socket mouth;
   - the leg axis is within 6° of the socket axis;
   - the tip is within 2.5 mm of the axis.

   The leg is then welded to the `socket{k}` follower body. The follower's slide and hinge joints are tied by a joint equality, `slide = pitch / (2π) · hinge`. The leg is left with one degree of freedom: turning moves it along the axis.
3. **Seat and release.** The slide range `[0, travel]` ends at the seat. Turning the leg back out to the mouth drops the weld, and the leg is free again.

Both constraints are switched with `MjData.eq_active`. Two parameters matter:

- **Follower inertia.** The follower bodies carry 20 g. With a near-zero mass the soft constraint becomes far too compliant, and the leg slides in without turning.
- **Thread stiffness.** The thread equality uses an explicit stiffness (`solref="-1e7 -6000"`) for the same reason.

Thread friction is a single `frictionloss` (0.03 N·m) on the follower hinge. The real hand-tightening torque has not been measured.

## Known limitations

- CPU MuJoCo prototype; the batched MuJoCo Warp version is not written yet.
- The catch weld is re-targeted to any leg by editing `eq_obj2id` at runtime. That field is shared by all worlds in a batched model, so the batched version will need one weld per leg–socket pair.
- Dimensions other than the overall size and mass are estimates.

## References

- [IKEA UTTER children's table](https://www.ikea.com/us/en/p/utter-childrens-table-indoor-outdoor-white-60357737/) (product page and assembly instructions)
- [Humanoid IKEA Assembly Challenge, IROS 2026](https://humanoid-ikea-assembly-challenge.github.io/)
- [G1 teleoperation dataset for the challenge (LeRobot format)](https://huggingface.co/datasets/BitRobot/G1_WBT_Dex1_Building-Children-Table)
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)

This project is not affiliated with IKEA or with the challenge organizers. The table geometry is an approximation built from public information.
