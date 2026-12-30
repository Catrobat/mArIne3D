import numpy as np
import pygltflib
import pytest
import trimesh

from animgen.animation.clip import AnimationClip
from animgen.animation.kinematics import compute_forward_kinematics
from animgen.animation.root_motion import (
    compute_root_motion,
    compute_segment_inertia,
    se3_exp,
    se3_log,
)
from animgen.animation.wave import chain_wave_generator
from animgen.core.armature import Armature, Bone
from animgen.io.glb_output import export_glb
from animgen.rigging.skinning import compute_auto_skin_weights

LENGTH = 2.0
RADIUS = 0.08
NUM_BONES = 12
DURATION = 1.0


def make_eel(num_bones=NUM_BONES):
    """A round body along the x-axis with its head at the origin."""
    x = np.linspace(0.0, LENGTH, 49)
    profile = np.column_stack([np.full_like(x, RADIUS), x])
    profile = np.vstack([[0.0, 0.0], profile, [0.0, LENGTH]])
    mesh = trimesh.creation.revolve(profile, sections=16)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))

    joints = np.zeros((num_bones + 1, 3))
    joints[:, 0] = np.linspace(0.0, LENGTH, num_bones + 1)
    bone = Bone(id="b0", head=tuple(joints[0]), tail=tuple(joints[1]))
    armature = Armature(bone)
    for i, joint in enumerate(joints[2:], start=1):
        bone = armature.add_connected_bone(bone, tail=tuple(joint))
        bone.id = f"b{i}"
    return mesh, armature, compute_auto_skin_weights(mesh, armature)


def make_wave(armature, frames=30, wave="travelling"):
    animation = chain_wave_generator(
        armature,
        list(range(len(armature.bones_list))),
        wave_amplitude=0.12,
        wave_duration=DURATION,
        frame_rate=frames / DURATION,
        num_waves=1.5,
        wave=wave,
    )
    return {t: [np.asarray(R) for R in frame] for t, frame in animation.items()}


@pytest.fixture(scope="module")
def eel():
    return make_eel()


def world_poses(armature, animation, inertia, transforms=None):
    """Rotation and center of mass of every bone, straight from forward kinematics."""
    rotations, centers = [], []
    for t in sorted(animation):
        root = None if transforms is None else transforms[t]
        R, positions = compute_forward_kinematics(armature, animation[t], root)
        R = np.array([R[b.id] for b in armature.bones_list])
        heads = np.array([positions[b.id][0] for b in armature.bones_list])
        rest = np.array([b.head for b in armature.bones_list])
        rotations.append(R)
        centers.append(heads + np.einsum("kij,kj->ki", R, inertia.centers - rest))
    return np.array(rotations), np.array(centers)


def total_impulse(rotations, centers, tensors, dt):
    """Linear and angular impulse from finite differences, in world coordinates."""
    impulses = []
    for f in range(1, len(centers) - 1):
        R = rotations[f]
        spin = np.einsum(
            "kij,klj->kil", (rotations[f + 1] - rotations[f - 1]) / (2 * dt), R
        )
        omega = np.stack([spin[:, 2, 1], spin[:, 0, 2], spin[:, 1, 0]], axis=-1)
        velocity = (centers[f + 1] - centers[f - 1]) / (2 * dt)
        p = np.einsum("kij,kjl,kml,km->ki", R, tensors[:, 3:, 3:], R, velocity)
        s = np.einsum("kij,kjl,kml,km->ki", R, tensors[:, :3, :3], R, omega)
        angular = (s + np.cross(centers[f], p)).sum(axis=0)
        impulses.append(np.concatenate([p.sum(axis=0), angular]))
    return np.array(impulses)


def test_se3_exp_log_round_trip():
    rng = np.random.default_rng(0)
    twists = rng.normal(size=(200, 6))
    twists[:, :3] *= (rng.uniform(0, 3.0, 200) / np.linalg.norm(twists[:, :3], axis=1))[
        :, None
    ]
    twists[:50, :3] *= 1e-6
    twists[0] = 0.0
    np.testing.assert_allclose(se3_log(se3_exp(twists)), twists, atol=1e-9)

    # A quarter turn about z while moving along x traces a circular arc
    arc = se3_exp(np.array([0.0, 0.0, np.pi / 2, 1.0, 0.0, 0.0]))
    np.testing.assert_allclose(arc[:3, 3], [2 / np.pi, 2 / np.pi, 0.0], atol=1e-12)


def test_segment_inertia_of_round_and_flat_bodies(eel):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights)
    assert np.sum(inertia.masses) == pytest.approx(abs(mesh.volume), rel=0.1)

    # A body that is tall along z meets far more water when it moves along y
    flat = mesh.copy()
    flat.vertices = flat.vertices * [1.0, 0.25, 1.0]
    dry = compute_segment_inertia(flat, armature, weights, added_mass=0.0)
    wet = compute_segment_inertia(flat, armature, weights, added_mass=1.0)
    added = (wet.tensors - dry.tensors)[NUM_BONES // 2, 3:, 3:]
    assert added[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert added[1, 1] > 5.0 * added[2, 2]


@pytest.mark.parametrize("added_mass", [0.0, 1.0])
def test_total_impulse_vanishes(eel, added_mass):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights, added_mass)
    frames = 120
    animation = make_wave(armature, frames=frames)
    motion = compute_root_motion(armature, animation, inertia, DURATION, loop=False)

    dt = DURATION / frames
    pinned = total_impulse(
        *world_poses(armature, animation, inertia), inertia.tensors, dt
    )
    solved = total_impulse(
        *world_poses(armature, animation, inertia, motion.transforms),
        inertia.tensors,
        dt,
    )
    for part in (slice(0, 3), slice(3, 6)):
        assert np.abs(solved[:, part]).max() < 0.01 * np.abs(pinned[:, part]).max()


def test_center_of_mass_rests_without_fluid(eel):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights, added_mass=0.0)
    share = inertia.masses / inertia.masses.sum()

    def sway(frames, solve):
        animation = make_wave(armature, frames=frames)
        transforms = None
        if solve:
            transforms = compute_root_motion(
                armature, animation, inertia, DURATION, loop=False
            ).transforms
        _, centers = world_poses(armature, animation, inertia, transforms)
        center = np.einsum("k,fki->fi", share, centers)
        return np.linalg.norm(center - center[0], axis=1).max()

    assert sway(30, solve=False) > 0.05 * LENGTH
    assert sway(30, solve=True) < 1e-3 * LENGTH
    # Second order in the time step
    assert sway(30, solve=True) / sway(60, solve=True) > 3.5


def test_travelling_wave_swims_head_first_and_reverses(eel):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights)
    animation = make_wave(armature)
    times = sorted(animation)
    animation[DURATION] = animation[times[0]]
    times.append(DURATION)
    backwards = {t: animation[s] for t, s in zip(times, reversed(times))}

    forward = compute_root_motion(armature, animation, inertia, DURATION, loop=False)
    reverse = compute_root_motion(armature, backwards, inertia, DURATION, loop=False)

    # The wave runs from the head at x = 0 to the tail, which pushes the body towards -x
    assert forward.stride[0] < -0.02 * LENGTH
    np.testing.assert_allclose(
        forward.transforms[DURATION] @ reverse.transforms[DURATION],
        np.eye(4),
        atol=1e-10,
    )


def test_retraced_stroke_has_no_stride(eel):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights)
    animation = make_wave(armature, wave="standing")
    motion = compute_root_motion(armature, animation, inertia, DURATION)
    np.testing.assert_allclose(motion.stride, 0.0, atol=1e-10)


def test_root_path_does_not_depend_on_timing(eel):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights)
    animation = make_wave(armature)
    warped = {t**2: frame for t, frame in animation.items()}
    motion = compute_root_motion(armature, animation, inertia, DURATION, loop=False)
    other = compute_root_motion(armature, warped, inertia, DURATION, loop=False)
    np.testing.assert_allclose(
        list(motion.transforms.values()), list(other.transforms.values()), atol=1e-12
    )


def test_stride_follows_the_orientation_of_the_model(eel):
    mesh, armature, weights = eel
    animation = make_wave(armature)
    G = trimesh.transformations.random_rotation_matrix(np.array([0.2, 0.7, 0.4]))
    G[:3, 3] = [0.3, -1.0, 0.5]
    Q = G[:3, :3]

    joints = [armature.bones_list[0].head] + [b.tail for b in armature.bones_list]
    joints = trimesh.transform_points(joints, G)
    bone = Bone(id="b0", head=tuple(joints[0]), tail=tuple(joints[1]))
    turned = Armature(bone)
    for i, joint in enumerate(joints[2:], start=1):
        bone = turned.add_connected_bone(bone, tail=tuple(joint))
        bone.id = f"b{i}"

    inertia = compute_segment_inertia(mesh, armature, weights)
    motion = compute_root_motion(armature, animation, inertia, DURATION)
    turned_inertia = compute_segment_inertia(
        mesh.copy().apply_transform(G), turned, weights
    )
    turned_motion = compute_root_motion(
        turned,
        {t: [Q @ R @ Q.T for R in frame] for t, frame in animation.items()},
        turned_inertia,
        DURATION,
    )
    np.testing.assert_allclose(turned_motion.stride, Q @ motion.stride, atol=1e-10)


def test_stride_barely_depends_on_the_number_of_bones():
    strides = []
    for num_bones in (16, 32):
        mesh, armature, weights = make_eel(num_bones)
        inertia = compute_segment_inertia(mesh, armature, weights)
        motion = compute_root_motion(armature, make_wave(armature), inertia, DURATION)
        strides.append(motion.stride[0])
    assert strides[0] == pytest.approx(strides[1], rel=0.1)


def make_eel_with_side_fin(frames):
    """One flapping fin on the side makes the skeleton branch and the motion 3D."""
    body, armature, weights = make_eel()
    animation = make_wave(armature, frames=frames)
    for t, frame in animation.items():
        flap = 0.6 * np.sin(2 * np.pi * t / DURATION)
        R = trimesh.transformations.rotation_matrix(flap, [1, 0, 0])[:3, :3]
        frame.append(R)

    fin = trimesh.creation.box(extents=(0.2, 0.5, 0.02))
    fin.apply_translation([0.5, RADIUS + 0.25, 0.0])
    bone = armature.add_unconnected_bone(
        armature.bones_list[2], head=(0.5, RADIUS, 0.0), tail=(0.5, RADIUS + 0.5, 0.0)
    )
    bone.id = "fin"
    no_body, no_fin = np.zeros(len(body.vertices)), np.zeros(len(fin.vertices))
    weights = {b_id: np.append(w, no_fin) for b_id, w in weights.items()}
    weights["fin"] = np.append(no_body, no_fin + 1.0)

    mesh = trimesh.util.concatenate([body, fin])
    return armature, animation, compute_segment_inertia(mesh, armature, weights)


def test_total_impulse_vanishes_with_a_fin_on_one_side():
    frames = 120
    armature, animation, inertia = make_eel_with_side_fin(frames)
    motion = compute_root_motion(armature, animation, inertia, DURATION, loop=False)

    dt = DURATION / frames
    pinned = total_impulse(
        *world_poses(armature, animation, inertia), inertia.tensors, dt
    )
    solved = total_impulse(
        *world_poses(armature, animation, inertia, motion.transforms),
        inertia.tensors,
        dt,
    )
    for part in (slice(0, 3), slice(3, 6)):
        assert np.abs(solved[:, part]).max() < 0.01 * np.abs(pinned[:, part]).max()


def test_loop_and_cycle_transform_restore_the_free_path_of_a_turning_body():
    armature, animation, inertia = make_eel_with_side_fin(frames=30)
    free = compute_root_motion(armature, animation, inertia, DURATION, loop=False)
    loop = compute_root_motion(armature, animation, inertia, DURATION, loop=True)

    drift = se3_log(loop.cycle_transform)
    assert np.linalg.norm(drift[:3]) > 1e-3
    start = loop.transforms[0.0]
    for t in animation:
        moved = se3_exp(t / DURATION * drift) @ loop.transforms[t]
        np.testing.assert_allclose(moved, start @ free.transforms[t], atol=1e-10)


def test_loop_is_seamless_and_centered(eel):
    mesh, armature, weights = eel
    inertia = compute_segment_inertia(mesh, armature, weights)
    animation = make_wave(armature)
    motion = compute_root_motion(armature, animation, inertia, DURATION)
    roots = np.array([motion.transforms[t] for t in sorted(animation)])

    # The step across the seam is no larger than the steps inside the cycle
    steps = np.linalg.norm(
        se3_log(np.linalg.inv(roots) @ np.roll(roots, -1, axis=0)), axis=1
    )
    assert steps[-1] < 1.1 * steps[:-1].max()

    _, centers = world_poses(armature, animation, inertia, motion.transforms)
    share = inertia.masses / inertia.masses.sum()
    np.testing.assert_allclose(
        np.einsum("k,fki->i", share, centers) / len(animation),
        share @ inertia.centers,
        atol=1e-9,
    )


def test_clip_bakes_and_exports_root_motion(eel, tmp_path):
    mesh, armature, weights = eel
    clip = AnimationClip("swim", DURATION, armature, True, skin_weights=weights)
    clip.add_animation_movements(
        chain_wave_generator,
        list_bones=list(range(NUM_BONES)),
        wave_amplitude=0.12,
        wave_duration=DURATION,
        frame_rate=10,
        num_waves=1.5,
    )

    def translation_channels():
        path = export_glb(mesh, tmp_path / "eel.glb", armature, weights, animation=clip)
        gltf = pygltflib.GLTF2().load(str(path))
        channels = gltf.animations[0].channels
        return gltf, [c for c in channels if c.target.path == "translation"]

    pinned = clip.bake(mesh)[0.0].vertices.copy()
    assert translation_channels()[1] == []

    motion = clip.solve_root_motion(mesh)
    assert motion.is_loop
    np.testing.assert_allclose(
        clip.bake(mesh)[0.0].vertices,
        trimesh.transform_points(pinned, motion.transforms[0.0]),
        atol=1e-6,
    )

    gltf, channels = translation_channels()
    assert [gltf.nodes[c.target.node].name for c in channels] == ["b0"]
    accessor = gltf.accessors[gltf.animations[0].samplers[channels[0].sampler].output]
    view = gltf.bufferViews[accessor.bufferView]
    exported = np.frombuffer(
        gltf.binary_blob(), np.float32, accessor.count * 3, view.byteOffset
    ).reshape(-1, 3)
    # The head sits at the origin, so it moves with the translation of the root
    expected = [motion.transforms[t][:3, 3] for t in sorted(clip.positions)]
    np.testing.assert_allclose(exported, expected, atol=1e-6)

    # New keyframes make the solved motion outdated
    clip.generate_animation()
    assert clip.root_motion is None


def test_invalid_input(eel):
    mesh, armature, weights = eel
    with pytest.raises(ValueError, match="non-negative"):
        compute_segment_inertia(mesh, armature, weights, added_mass=-1.0)
    with pytest.raises(ValueError, match="encloses any volume"):
        compute_segment_inertia(mesh, armature, {})
    inertia = compute_segment_inertia(mesh, armature, weights)
    with pytest.raises(ValueError, match="two keyframes"):
        compute_root_motion(armature, {0.0: [np.eye(3)] * NUM_BONES}, inertia, DURATION)
