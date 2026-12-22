"""
Assignment 5 - validation of the SDT scene parameters with plain MuJoCo.

The semantic_digital_twin notebook builds the same scene (URDF -> world, free base,
milk + cup on the counter, RGB-D camera on camera_mj_link, servos on the robot joints).
This script reproduces it directly in MuJoCo to check, before using the GUI:
  * object heights  (milk/cup rest on the 0.90 m counter, no floating/clipping)
  * reach           (arm IK solution for the milk with the instructor's 2-DOF arm)
  * camera view     (camera_mj_link sees counter, milk and cup)
  * servo gains     (arm holds pose, gripper holds the 1.06 kg carton, base drives)
and saves robot-camera RGB-D images for the approach / grasp / lift phases.

Run:  MUJOCO_GL=egl python3 sdt_validation.py      (needs: mujoco, numpy, matplotlib)
"""
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
URDF = HERE / "urdf" / "new_root.urdf"
OUT = HERE / "validation"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- scene numbers (same as notebook Q2)
COUNTER_TOP_Z = 0.90                  # counter_link box 0.60 x 1.20 x 0.90, centre (1.90, -2.0, 0.45)
COUNTER_FRONT_X = 1.60                # front edge facing the robot
MILK_SIZE = (0.07, 0.07, 0.195)
MILK_MASS = 1.06
CUP_SIZE = (0.04, 0.10)               # radius, height
MILK_POS = (COUNTER_FRONT_X + 0.10, -1.95, COUNTER_TOP_Z + MILK_SIZE[2] / 2)
CUP_POS = (COUNTER_FRONT_X + 0.10, -1.75, COUNTER_TOP_Z + CUP_SIZE[1] / 2)
ROBOT_START = (0.40, -1.95, 0.005)    # arm (1.17 m) clears the counter front at 1.60 m
GRASP_BASE_X = 0.895                  # base x for the grasp (from the IK below)
MU_CARTON = 0.35                      # dry carton friction (Tutorial 4)

# ----------------------------------------------------------------- servo gains (same as notebook Q4)
GAINS = {
    "left_wheel_joint":     ("velocity", dict(kv=4.0), 10.0),
    "right_wheel_joint":    ("velocity", dict(kv=4.0), 10.0),
    "shoulder_pitch_joint": ("position", dict(kp=1000.0, kv=80.0), 50.0),
    "elbow_pitch_joint":    ("position", dict(kp=500.0, kv=35.0), 35.0),
    "left_finger_joint":    ("position", dict(kp=1500.0, kv=40.0), 20.0),
    "right_finger_joint":   ("position", dict(kp=1500.0, kv=40.0), 20.0),
}

# ----------------------------------------------------------------- arm kinematics (instructor's robot)
L1, L2E = 0.55, 0.50 + 0.12           # upper arm; forearm + palm->TCP (no wrist: gripper collinear)
SHOULDER_Z = 0.08 + 0.12 + 0.12 + 0.035


def arm_ik(dx, dz):
    """Joint angles (q1, q2) putting the TCP at (dx, dz) relative to the shoulder.
    URDF pitch axis +y: positive angle tilts the link DOWN, so z = -(L1 sin q1 + L2 sin(q1+q2)).
    Returns the solution with the flattest gripper (elbow above the line shoulder->TCP)."""
    d2 = dx * dx + dz * dz
    c2 = (d2 - L1 ** 2 - L2E ** 2) / (2 * L1 * L2E)
    if abs(c2) > 1:
        raise ValueError(f"unreachable: {np.sqrt(d2):.3f} m > {L1 + L2E:.2f} m")
    best = None
    for s in (+1, -1):
        a2 = s * np.arccos(c2)                                  # angles measured with z up
        a1 = np.arctan2(dz, dx) - np.arctan2(L2E * np.sin(a2), L1 + L2E * np.cos(a2))
        q1, q2 = -a1, -a2
        if -1.57 <= q1 <= 0 and -2.35 <= q2 <= 1.57:
            if best is None or abs(q1 + q2) < abs(sum(best)):
                best = (q1, q2)
    return best


def build_model():
    urdf = URDF.read_text()
    # Free (6-DoF) base like Connection6DoF in the notebook; keep all links as separate bodies.
    urdf = urdf.replace(
        '<joint name="world_to_robot_joint" type="fixed">', '<joint name="world_to_robot_joint" type="floating">')
    urdf = urdf.replace(
        '<link name="base_link"/>',
        '<link name="base_link"><inertial><mass value="0.1"/>'
        '<inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>')
    urdf = urdf.replace(
        '<robot name="domestic_serving_system">',
        '<robot name="domestic_serving_system"><mujoco><compiler fusestatic="false" '
        'discardvisual="true" inertiafromgeom="auto" balanceinertia="true"/></mujoco>')
    spec = mujoco.MjSpec.from_string(urdf)
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # recommended by MuJoCo for grasping
    spec.option.impratio = 10.0                            # stiffer friction -> less creep slip
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480

    wb = spec.worldbody
    wb.add_light(pos=[1.0, -1.5, 3.0], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], rgba=[1, 1, 0, 1])

    milk = wb.add_body(name="milk_box", pos=MILK_POS)
    milk.add_freejoint()
    milk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in MILK_SIZE], mass=MILK_MASS,
                  rgba=[1, 0, 0, 1], friction=[MU_CARTON, 0.005, 0.0001], priority=1, condim=4)
    cup = wb.add_body(name="blue_cup", pos=CUP_POS)
    cup.add_freejoint()
    cup.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CUP_SIZE[0], CUP_SIZE[1] / 2], mass=0.25,
                 rgba=[0, 0, 1, 1])

    spec.body("camera_mj_link").add_camera(name="camera_mj_link_rgbd", fovy=58.0)
    pos, target = np.array([0.1, -3.4, 1.9]), np.array([1.25, -1.95, 0.85])
    f = (target - pos) / np.linalg.norm(target - pos)
    x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(x, f)
    wb.add_camera(name="overview", pos=pos, xyaxes=[*x, *y])

    for jname, (kind, g, lim) in GAINS.items():
        act = spec.add_actuator(name=f"{jname}_servo", target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(**g) if kind == "position" else act.set_to_velocity(**g)
        act.forcelimited = True
        act.forcerange = [-lim, lim]
        if kind == "position":
            act.ctrllimited = False
    return spec.compile()


def main():
    model = build_model()
    data = mujoco.MjData(model)
    jid = lambda n: model.joint(n).id
    qadr = lambda n: model.jnt_qposadr[jid(n)]
    aid = lambda n: model.actuator(f"{n}_servo").id
    body = lambda n: model.body(n).id

    # initial base pose (free joint qpos = x y z qw qx qy qz)
    fq = qadr("world_to_robot_joint")
    data.qpos[fq:fq + 7] = [*ROBOT_START, 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 480, 640)

    def render(cam, name):
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering(); renderer.update_scene(data, camera=cam)
        depth = renderer.render().copy(); renderer.disable_depth_rendering()
        if cam == "overview":
            plt.imsave(OUT / f"{name}.png", rgb); return
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].imshow(rgb); ax[0].set_title(f"RGB ({name})"); ax[0].axis("off")
        im = ax[1].imshow(np.clip(depth, 0, 5), cmap="plasma"); ax[1].set_title("Depth [m]"); ax[1].axis("off")
        fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04); fig.tight_layout()
        fig.savefig(OUT / f"{name}_rgbd_panel.png", dpi=110); plt.close(fig)

    def step(seconds, ctrl_fn=None):
        for _ in range(int(seconds / model.opt.timestep)):
            if ctrl_fn: ctrl_fn()
            mujoco.mj_step(model, data)

    def set_arm(q1, q2):
        data.ctrl[aid("shoulder_pitch_joint")] = q1
        data.ctrl[aid("elbow_pitch_joint")] = q2

    def set_fingers(q):
        data.ctrl[aid("left_finger_joint")] = q
        data.ctrl[aid("right_finger_joint")] = q

    def wheels(w):
        data.ctrl[aid("left_wheel_joint")] = w
        data.ctrl[aid("right_wheel_joint")] = w

    def contact_normals():
        """Normal force [N] from each finger on the milk carton."""
        out = {}
        milk_b = body("milk_box")
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            if milk_b in (b1, b2):
                other = model.body(b2 if b1 == milk_b else b1).name
                if "finger" in other:
                    f = np.zeros(6); mujoco.mj_contactForce(model, data, i, f)
                    out[other] = out.get(other, 0.0) + f[0]
        return out

    tcp = lambda: data.xpos[body("gripper_tcp_link")].copy()
    milk = lambda: data.xpos[body("milk_box")].copy()
    base = lambda: data.xpos[body("base_link")].copy()
    base_tilt = lambda: np.degrees(np.arccos(np.clip(data.xmat[body("plate_bottom")][8], -1, 1)))

    # gripper target: 2.5 cm beyond the carton centre so the 10 cm fingers overlap most of it
    gx = MILK_POS[0] - GRASP_BASE_X + 0.025
    gz = MILK_POS[2] - SHOULDER_Z
    q_grasp = arm_ik(gx, gz)
    pitch = -(q_grasp[0] + q_grasp[1])                       # gripper pitch up
    back = 0.12
    q_pre = arm_ik(gx - back * np.cos(pitch), gz - back * np.sin(pitch))
    q_lift = arm_ik(gx, gz + 0.10)
    print(f"IK grasp q=({q_grasp[0]:+.3f}, {q_grasp[1]:+.3f}) rad, gripper pitch {np.degrees(pitch):.1f} deg up")
    print(f"IK pre   q=({q_pre[0]:+.3f}, {q_pre[1]:+.3f}),  lift q=({q_lift[0]:+.3f}, {q_lift[1]:+.3f})")

    report = {}
    # --- phase 0: start - arm horizontal and low (below the camera's line of sight), fingers open
    set_arm(0.0, 0.0); set_fingers(0.015); wheels(0.0)
    step(2.0)
    report["milk_z_rest"] = milk()[2]
    report["cup_z_rest"] = data.xpos[body("blue_cup")][2]
    report["tcp_start"] = tcp()
    render("camera_mj_link_rgbd", "0_start"); render("overview", "overview_0_start")
    # raise the arm into the pre-grasp shape (tip moves back, away from the counter)
    for a in np.linspace(0, 1, 150):
        set_arm(*(np.array(q_pre) * a)); step(0.01)
    step(1.0)

    # --- phase 1: approach - drive straight until the base reaches the grasp position
    v = 2.0                                                 # wheel speed [rad/s] -> 0.16 m/s
    t = 0.0
    while base()[0] < GRASP_BASE_X - 0.004 and t < 10:
        wheels(v); step(0.01); t += 0.01
    wheels(0.0); step(1.5)
    report["base_after_approach"] = base()
    render("camera_mj_link_rgbd", "1_approach"); render("overview", "overview_1_approach")

    # --- phase 2: grasp - extend into the carton, then close the fingers
    for a in np.linspace(0, 1, 100):
        set_arm(*(np.array(q_pre) * (1 - a) + np.array(q_grasp) * a)); step(0.015)
    step(0.5)
    report["tcp_minus_milk_before_close"] = tcp() - milk()
    set_fingers(-0.045)                                     # contact at -0.0275 -> servo force hits 20 N cap
    step(1.5)
    report["finger_force"] = [data.actuator_force[aid(n)] for n in ("left_finger_joint", "right_finger_joint")]
    report["contact_normal"] = contact_normals()
    render("camera_mj_link_rgbd", "2_grasp"); render("overview", "overview_2_grasp")

    # --- phase 3: lift 10 cm
    z0, rel0 = milk()[2], milk() - tcp()
    for a in np.linspace(0, 1, 300):                        # 3 s: slow lift keeps m(g+a) small
        set_arm(*(np.array(q_grasp) * (1 - a) + np.array(q_lift) * a)); step(0.01)
    step(1.5)
    report["milk_lift"] = milk()[2] - z0
    report["slip"] = np.linalg.norm((milk() - tcp()) - rel0)
    report["shoulder_elbow_torque"] = [data.actuator_force[aid(n)] for n in ("shoulder_pitch_joint", "elbow_pitch_joint")]
    report["base_tilt_deg"] = base_tilt()
    render("camera_mj_link_rgbd", "3_lift"); render("overview", "overview_3_lift")

    print("\n--- results ---")
    print(f"milk centre z at rest  {report['milk_z_rest']:.4f} m (expected {MILK_POS[2]:.4f}: rests on 0.90 m counter)")
    print(f"cup  centre z at rest  {report['cup_z_rest']:.4f} m (expected {CUP_POS[2]:.4f})")
    print(f"TCP at start (arm low) {np.round(report['tcp_start'], 3)}  (counter front x = {COUNTER_FRONT_X})")
    print(f"base after approach    {np.round(report['base_after_approach'], 3)}  (target x {GRASP_BASE_X})")
    print(f"TCP - milk before close {np.round(report['tcp_minus_milk_before_close'], 3)}")
    print(f"finger servo forces    {np.round(report['finger_force'], 1)} N (limit 20 N)")
    print(f"finger contact normals { {k: round(v, 1) for k, v in report['contact_normal'].items()} } N")
    need = MILK_MASS * 9.81 / (2 * MU_CARTON)
    print(f"  needed per finger (a=0): {need:.1f} N  (2*mu*Fn >= m*g, mu={MU_CARTON})")
    print(f"milk lifted by         {report['milk_lift']*100:.1f} cm, slip in grip {report['slip']*1000:.1f} mm")
    print(f"shoulder/elbow torque  {np.round(report['shoulder_elbow_torque'], 1)} N m (limits 50 / 35)")
    print(f"base tilt              {report['base_tilt_deg']:.2f} deg")
    print("images in", OUT)


if __name__ == "__main__":
    main()
