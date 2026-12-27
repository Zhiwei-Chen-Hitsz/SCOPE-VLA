"""Open the frozen Piper Ball Y scene, step physics and check both RGB views."""
import argparse
import json
import sys
import traceback
from pathlib import Path

from check import MAPPING, ROOT, USD, verify

PHYSICS = ROOT / "simulation/physics"
ARM = "/World/Piper"
CAMERAS = ("/World/Third", ARM + "/gripper_base/Wrist")
# The source initializer uses coords(3). Only the three initial poses are needed.
POSITIONS = {
    "/World/Ball": (0.7012328303861972, 0.6287698761507491, 0.022499999999999964),
    "/World/Bottle": (0.9246594029578565, 0.6114294476401019, 0.0),
    "/World/Plate": (0.6875, 0.6315, 0.0),
}


def load_cases(path=ROOT / "simulation/cases.jsonl"):
    import numpy as np

    cases = {}
    for line in path.read_text(encoding="utf8").splitlines():
        item = json.loads(line)
        key = item["id"]
        if key in cases:
            raise ValueError(f"Duplicate Y case {key}")
        for name, shape in (("positions", (3, 3)), ("q", (7,))):
            values = np.asarray(item[name], dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in {key}")
        cases[key] = item
    if set(cases) != {f"E{i:02d}" for i in range(50)}:
        raise ValueError("Expected Y cases E00 through E49")
    return cases


def reset_case(world, arm, bodies, mapping, case):
    import numpy as np
    from physics import rigid_grip

    target = mapping.to_sim(np.asarray(case["q"], dtype=float))
    arm.set_joint_positions(target[None].astype("f"))
    arm.set_joint_velocities(np.zeros((1, 9), "f"))
    for name, xyz in zip(("Ball", "Bottle", "Plate"), case["positions"], strict=True):
        body = bodies[name]
        body.set_world_poses(np.array([xyz], "f"), np.array([[1, 0, 0, 0]], "f"))
        if name != "Plate":
            body.set_velocities(np.zeros((1, 6), "f"))
    for _ in range(120):
        arm.set_joint_position_targets(rigid_grip.drive(target)[None].astype("f"))
        world.step(render=False)


def camera_pose(calibration, wrist):
    import numpy as np
    from scipy.spatial.transform import Rotation

    position = np.array(calibration[:3])
    rotation = Rotation.from_rotvec(calibration[3:6]).as_matrix()
    if wrist:
        position[2] -= 0.0045
        rotation = rotation @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).T
    # Optical frame to the USD camera convention.
    return position, rotation @ np.diag([1, -1, -1])


def configure(stage, cfg):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
    from physics import pad_physics, rigid_grip

    def pose(prim, xyz, rotation):
        transform = UsdGeom.Xformable(prim)
        transform.ClearXformOpOrder()
        transform.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
        q = Rotation.from_matrix(rotation).as_quat()
        orient = transform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        orient.Set(Gf.Quatd(float(q[3]), Gf.Vec3d(*map(float, q[:3]))))

    if (UsdGeom.GetStageMetersPerUnit(stage), str(UsdGeom.GetStageUpAxis(stage))) != (1, "Z"):
        raise ValueError("Expected a Z-up, meter-scale asset")
    rotation = Rotation.from_euler("z", cfg["yaw_rad"]).as_matrix()
    pose(stage.GetPrimAtPath(ARM), cfg["base_m"], rotation)
    for path, name in zip(CAMERAS, ("third", "wrist")):
        camera = UsdGeom.Camera.Get(stage, path)
        pose(camera.GetPrim(), *camera_pose(cfg[name], name == "wrist"))
        camera.GetFocalLengthAttr().Set(cfg[name][6] / 40)
    for path, xyz in POSITIONS.items():
        prim = stage.GetPrimAtPath(path)
        pose(prim, xyz, np.eye(3))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
    UsdPhysics.RigidBodyAPI.Get(stage, "/World/Plate").CreateKinematicEnabledAttr(True)
    rigid_grip.attach(stage, PhysxSchema, UsdPhysics)
    pad_physics.setup(stage, PhysxSchema, UsdPhysics, PHYSICS / "Y")


def build(cfg):
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from isaacsim.core.utils.stage import open_stage
    from mapper import NAMES, PiperMap

    if not open_stage(str(ROOT / USD)):
        raise RuntimeError("Could not open Y asset")
    stage = omni.usd.get_context().get_stage()
    if Path(stage.GetRootLayer().realPath).resolve() != ROOT / USD:
        raise RuntimeError("Unexpected USD root layer")
    configure(stage, cfg)
    world = World(stage_units_in_meters=1, physics_dt=1/240, rendering_dt=1/15)
    arm = world.scene.add(Articulation(ARM, name="robot"))
    bodies = {}
    for path in (*POSITIONS, ARM + "/gripper_base", ARM + "/gripper_link1", ARM + "/gripper_link2"):
        name = path.split("/")[-1]
        bodies[name] = world.scene.add(RigidPrim(path, name=name))
    world.reset()
    if tuple(arm.dof_names) != NAMES:
        raise ValueError(f"Unexpected USD joint order: {arm.dof_names}")
    base, quat = arm.get_world_poses()
    np.testing.assert_allclose(base[0], cfg["base_m"], atol=1e-6)
    expected = np.array([np.cos(cfg["yaw_rad"]/2), 0, 0, np.sin(cfg["yaw_rad"]/2)])
    np.testing.assert_allclose(abs(quat[0] @ expected), 1, atol=1e-6)
    load = json.loads((PHYSICS / "load.json").read_bytes())
    radius = stage.GetPrimAtPath("/World/Ball/Shape").GetAttribute("radius").Get()
    np.testing.assert_allclose(2 * radius, load["diameter_m"])
    kp = np.array([[20000]*6 + [1800] + [load["kp_N_m"]]*2], dtype="f")
    kd = np.array([[800]*6 + [45] + [load["kd_Ns_m"]]*2], dtype="f")
    arm.set_gains(kps=kp, kds=kd)
    np.testing.assert_allclose(arm.get_gains(), (kp, kd), rtol=1e-5)
    np.testing.assert_allclose(arm.get_max_efforts()[0, 7:], load["finger_max_N"])
    return world, arm, bodies, PiperMap(cfg)


def render_pair(world):
    import numpy as np
    import omni.replicator.core as rep

    products = [rep.create.render_product(path, (640, 480)) for path in CAMERAS]
    sensors = []
    try:
        for product in products:
            sensor = rep.AnnotatorRegistry.get_annotator("rgb")
            sensor.attach([product])
            sensors.append(sensor)
        for _ in range(6):
            for _ in range(12):
                world.render()
            frames = [np.asarray(sensor.get_data()) for sensor in sensors]
            if all(f.shape in ((480, 640, 3), (480, 640, 4)) and f.dtype == np.uint8
                   and np.ptp(f[:, :, :3]) > 0 for f in frames):
                return np.hstack([f[:, :, :3] for f in frames])
        raise RuntimeError("Expected two nonempty 640x480 RGB frames")
    finally:
        for sensor in sensors:
            sensor.detach()
        for product in products:
            product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", metavar="E00..E49", help="reset to a fixed Y start")
    parser.add_argument("--preview", type=Path, help="save a new side-by-side PNG")
    args = parser.parse_args()
    if args.preview and (args.preview.exists() or args.preview.suffix.lower() != ".png"):
        parser.error("--preview requires a new .png file")
    if args.preview:
        args.preview = args.preview.absolute()
    if not __debug__:
        parser.error("The pinned PhysX helpers require assertions. Disable Python optimization.")
    cfg = verify()
    cases = load_cases()
    if args.case is not None and args.case not in cases:
        parser.error("Expected a case ID from E00 to E49")
    sys.path.insert(0, str((ROOT / MAPPING).parent))
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "anti_aliasing": 0})
    try:
        import numpy as np

        world, arm, bodies, mapping = build(cfg)
        start = world.current_time_step_index
        steps = 120 if args.case else 24
        if args.case:
            reset_case(world, arm, bodies, mapping, cases[args.case])
        else:
            for _ in range(steps):
                world.step(render=False)
        if world.current_time_step_index - start != steps:
            raise RuntimeError("Physics clock mismatch")
        measured = mapping.to_real(arm.get_joint_positions()[0], actual=True)
        xyz = bodies["Ball"].get_world_poses()[0][0]
        np.testing.assert_allclose(xyz[2], 0.0225, atol=0.001)
        image = render_pair(world)
        if args.preview:
            from PIL import Image
            with args.preview.open("xb") as output:
                Image.fromarray(image).save(output, format="PNG")
        print(f"Y READY | case={args.case or 'preview'} | steps={steps} | views=2x640x480 | ball_z_m={xyz[2]:.6f} "
              f"| measured_dofs={measured.size}", flush=True)
    except Exception:
        traceback.print_exc()
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise SystemExit(1)
    finally:
        app.close()


if __name__ == "__main__":
    main()
