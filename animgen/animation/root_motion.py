"""
Momentum-conserving root motion for procedural swimming clips.

An animation clip stores local bone rotations only, so the root joint stays nailed
in place and the whole body swings around it. This module recovers the missing
rigid motion ``g(t)`` of the root from the change of body shape alone.

Every bone is treated as an elliptic segment that carries its own inertia plus the
inertia of the water it pushes sideways (slender-body added mass). Starting from
rest, the total impulse of body and fluid has to remain zero, which fixes the twist
of the root for every change of shape:

    xi = -(sum_i Ad_i^T M_i Ad_i)^-1 (sum_i Ad_i^T M_i xi_i),    Ad_i = Ad(h_i^-1)

``h_i`` is the pose of bone ``i`` relative to the root, ``xi_i`` its body twist and
``M_i`` its 6x6 inertia. Twists are ordered (angular, linear).

This is an animation heuristic, not a swimming simulator: viscosity, vortex shedding
and the interaction between segments are ignored. Real fish gain most of their thrust
from the wake they shed, so expect the stride to be much shorter than in nature.

References
----------
.. [1] Kanso, E., Marsden, J. E., Rowley, C. W., & Melli-Huber, J. B. (2005).
       Locomotion of articulated bodies in a perfect fluid. Journal of Nonlinear
       Science, 15(4), 255-289. https://doi.org/10.1007/s00332-004-0650-9
.. [2] Lighthill, M. J. (1960). Note on the swimming of slender fish. Journal of
       Fluid Mechanics, 9(2), 305-317. https://doi.org/10.1017/S0022112060001110
"""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from animgen.animation.kinematics import compute_forward_kinematics
from animgen.core.armature import Armature
from animgen.core.types import Animation, TimeSeconds


@dataclass(frozen=True)
class SegmentInertia:
    """
    Inertia of every bone segment in the rest pose, for a body of unit density.

    Attributes
    ----------
    masses : (K,) np.ndarray
        Mass of each segment, without added mass.
    centers : (K, 3) np.ndarray
        Rest position of the center of mass of each segment.
    tensors : (K, 6, 6) np.ndarray
        Inertia about ``centers`` along the rest axes, including added mass.
    """

    masses: np.ndarray
    centers: np.ndarray
    tensors: np.ndarray


@dataclass(frozen=True)
class RootMotion:
    """
    Rigid motion of the root over a clip.

    Attributes
    ----------
    transforms : dict[TimeSeconds, np.ndarray]
        Mapping from keyframe time to the (4, 4) rigid transform of the whole skeleton.
    stride : (3,) np.ndarray
        Displacement of the body over the clip. For looping clips it is removed from
        ``transforms``, so the application has to move the model by it once per cycle.
    cycle_transform : (4, 4) np.ndarray
        The same displacement as a rigid transform ``C``. It also holds the change of
        heading of an animal that turns, which then has to be moved by
        ``se3_exp(t / duration * se3_log(C))`` instead of along a straight line.
    is_loop : bool
        Whether the clip was closed into a seamless loop.
    """

    transforms: dict[TimeSeconds, np.ndarray]
    stride: np.ndarray
    cycle_transform: np.ndarray
    is_loop: bool


def _hat(w: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrices of shape (..., 3, 3) with ``_hat(w) @ v == cross(w, v)``."""
    out = np.zeros(w.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 1], out[..., 0, 2] = -w[..., 2], w[..., 1]
    out[..., 1, 0], out[..., 1, 2] = w[..., 2], -w[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -w[..., 1], w[..., 0]
    return out


def _left_jacobian(w: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3), which couples rotation and translation in SE(3)."""
    angle_sq = np.sum(w**2, axis=-1)[..., None, None]
    small = angle_sq < 1e-8
    safe_sq = np.where(small, 1.0, angle_sq)
    angle = np.sqrt(safe_sq)
    a = np.where(small, 0.5 - angle_sq / 24.0, (1.0 - np.cos(angle)) / safe_sq)
    b = np.where(
        small, 1.0 / 6.0 - angle_sq / 120.0, (angle - np.sin(angle)) / (safe_sq * angle)
    )
    W = _hat(w)
    return np.eye(3) + a * W + b * (W @ W)


def se3_exp(twist: np.ndarray) -> np.ndarray:
    """
    Exponential map of SE(3).

    Parameters
    ----------
    twist : (..., 6) np.ndarray
        Twists ordered (angular, linear).

    Returns
    -------
    transform : (..., 4, 4) np.ndarray
        The rigid transforms.
    """
    twist = np.asarray(twist, dtype=np.float64)
    w, v = twist[..., :3], twist[..., 3:]
    out = np.zeros(twist.shape[:-1] + (4, 4), dtype=np.float64)
    rotations = Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix()
    out[..., :3, :3] = rotations.reshape(w.shape[:-1] + (3, 3))
    out[..., :3, 3] = (_left_jacobian(w) @ v[..., None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def se3_log(transform: np.ndarray) -> np.ndarray:
    """
    Principal logarithm of SE(3), the inverse of :func:`se3_exp` below a half turn.

    Parameters
    ----------
    transform : (..., 4, 4) np.ndarray
        Rigid transforms.

    Returns
    -------
    twist : (..., 6) np.ndarray
        Twists ordered (angular, linear).
    """
    transform = np.asarray(transform, dtype=np.float64)
    w = Rotation.from_matrix(transform[..., :3, :3].reshape(-1, 3, 3)).as_rotvec()
    w = w.reshape(transform.shape[:-2] + (3,))
    v = np.linalg.solve(_left_jacobian(w), transform[..., :3, 3, None])[..., 0]
    return np.concatenate([w, v], axis=-1)


def _inverse(transform: np.ndarray) -> np.ndarray:
    """Inverse of rigid transforms of shape (..., 4, 4)."""
    out = np.zeros_like(transform)
    R_inv = np.swapaxes(transform[..., :3, :3], -1, -2)
    out[..., :3, :3] = R_inv
    out[..., :3, 3] = -(R_inv @ transform[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def _adjoint(transform: np.ndarray) -> np.ndarray:
    """Adjoint matrices of shape (..., 6, 6) acting on (angular, linear) twists."""
    R = transform[..., :3, :3]
    out = np.zeros(transform.shape[:-2] + (6, 6), dtype=np.float64)
    out[..., :3, :3] = R
    out[..., 3:, 3:] = R
    out[..., 3:, :3] = _hat(transform[..., :3, 3]) @ R
    return out


def compute_segment_inertia(
    mesh: trimesh.Trimesh,
    armature: Armature,
    skin_weights: dict[str, np.ndarray],
    added_mass: float = 1.0,
) -> SegmentInertia:
    """
    Estimate the inertia of every bone from the skinned mesh.

    The cross-section of a bone is approximated by an ellipse with the same second
    moments as the surface skinned to it. This is exact for a round body. For a very
    flat one the wide half-width comes out up to 18% too small and the narrow one up
    to 16% too large.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The mesh in rest pose.
    armature : Armature
        The armature hierarchy in rest pose.
    skin_weights : dict[str, np.ndarray]
        Mapping from bone ID to 1D array of per-vertex skinning weights.
    added_mass : float, default=1.0
        Density of the fluid relative to the body. 1.0 is a neutrally buoyant animal
        and 0.0 is a body in empty space, which can recoil but not swim.

    Returns
    -------
    inertia : SegmentInertia
        Inertia of the segments, ordered like ``armature.bones_list``.
    """
    if added_mass < 0.0:
        raise ValueError("added_mass must be non-negative.")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertex_areas = np.zeros(len(vertices), dtype=np.float64)
    np.add.at(vertex_areas, mesh.faces, mesh.area_faces[:, None] / 3.0)

    num_bones = len(armature.bones_list)
    masses = np.zeros(num_bones, dtype=np.float64)
    centers = np.zeros((num_bones, 3), dtype=np.float64)
    tensors = np.zeros((num_bones, 6, 6), dtype=np.float64)

    for i, bone in enumerate(armature.bones_list):
        head = np.asarray(bone.head, dtype=np.float64)
        tail = np.asarray(bone.tail, dtype=np.float64)
        centers[i] = (head + tail) / 2.0
        length = float(np.linalg.norm(tail - head))
        weights = vertex_areas * np.asarray(skin_weights.get(bone.id, 0.0))
        total_weight = float(np.sum(weights))
        if length < 1e-9 or total_weight < 1e-12:
            continue

        # Second moments of the skinned surface in the plane across the bone
        axis = (tail - head) / length
        lateral = vertices - centers[i]
        lateral = lateral - (lateral @ axis)[:, None] * axis
        offset = weights @ lateral / total_weight
        centers[i] += offset
        lateral = lateral - offset
        covariance = (lateral * weights[:, None]).T @ lateral / total_weight
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        # The bone axis spans the null space, so it is dropped explicitly
        keep = np.argsort(np.abs(eigenvectors.T @ axis))[:2]
        a, b = np.sqrt(2.0 * np.maximum(eigenvalues[keep], 0.0))
        frame = np.column_stack([eigenvectors[:, keep], axis])

        mass = np.pi * a * b * length
        slenderness = length**2 / 12.0
        # Water pushed aside per unit velocity along the axes u (half-width a) and v (b)
        added_u = added_mass * np.pi * b**2 * length
        added_v = added_mass * np.pi * a**2 * length
        added_roll = added_mass * np.pi / 8.0 * (a**2 - b**2) ** 2 * length
        angular = [
            mass * (b**2 / 4.0 + slenderness) + added_v * slenderness,
            mass * (a**2 / 4.0 + slenderness) + added_u * slenderness,
            mass * (a**2 + b**2) / 4.0 + added_roll,
        ]
        linear = [mass + added_u, mass + added_v, mass]

        masses[i] = mass
        tensors[i, :3, :3] = frame @ np.diag(angular) @ frame.T
        tensors[i, 3:, 3:] = frame @ np.diag(linear) @ frame.T

    if not np.any(masses > 0.0):
        raise ValueError("No bone encloses any volume of the mesh.")

    return SegmentInertia(masses=masses, centers=centers, tensors=tensors)


def _segment_poses(
    armature: Armature, animation: Animation, centers: np.ndarray
) -> np.ndarray:
    """Pose (F, K, 4, 4) of every segment about its center of mass, with a fixed root."""
    bones = armature.bones_list
    heads = np.array([bone.head for bone in bones], dtype=np.float64)
    poses = np.zeros((len(animation), len(bones), 4, 4), dtype=np.float64)
    poses[..., 3, 3] = 1.0
    for f, time in enumerate(sorted(animation)):
        rotations, positions = compute_forward_kinematics(armature, animation[time])
        R = np.array([rotations[bone.id] for bone in bones])
        posed_heads = np.array([positions[bone.id][0] for bone in bones])
        poses[f, :, :3, :3] = R
        poses[f, :, :3, 3] = posed_heads + (R @ (centers - heads)[..., None])[..., 0]
    return poses


def _root_step(
    pose_a: np.ndarray, pose_b: np.ndarray, tensors: np.ndarray
) -> np.ndarray:
    """
    Root twist that keeps the impulse at zero while the shape changes from a to b.

    The adjoints are evaluated halfway between both poses. Swapping a and b therefore
    negates the result exactly, so a stroke that is retraced leads to no net motion.
    """
    twists = se3_log(_inverse(pose_a) @ pose_b)
    Ad = _adjoint(_inverse(pose_a @ se3_exp(twists / 2.0)))
    momentum_map = np.swapaxes(Ad, -1, -2) @ tensors
    locked_inertia = np.sum(momentum_map @ Ad, axis=0)
    impulse = np.sum(momentum_map @ twists[..., None], axis=0)[:, 0]
    return -np.linalg.solve(locked_inertia, impulse)


def compute_root_motion(
    armature: Armature,
    animation: Animation,
    inertia: SegmentInertia,
    duration: TimeSeconds,
    loop: bool = True,
) -> RootMotion:
    """
    Compute the motion of the root that conserves the momentum of body and fluid.

    Parameters
    ----------
    armature : Armature
        The armature hierarchy.
    animation : Animation
        Mapping from timestamp to local bone rotations.
    inertia : SegmentInertia
        Inertia of the bones, see :func:`compute_segment_inertia`.
    duration : TimeSeconds
        Duration of the clip, which is the period of a looping clip.
    loop : bool, default=True
        If True, the net displacement per cycle is taken out evenly over the cycle and
        returned as ``stride``, and the remaining motion is centered on the rest pose.
        If False, the body starts at the rest pose and swims away.

    Returns
    -------
    root_motion : RootMotion
        The transforms of the root at every timestamp of ``animation``.
    """
    if len(animation) < 2:
        raise ValueError("At least two keyframes are required to compute root motion.")

    times = np.array(sorted(animation), dtype=np.float64)
    poses = _segment_poses(armature, animation, inertia.centers)
    path = [np.eye(4)]
    for pose_a, pose_b in zip(poses, poses[1:]):
        path.append(path[-1] @ se3_exp(_root_step(pose_a, pose_b, inertia.tensors)))
    roots = np.array(path)

    share = inertia.masses / np.sum(inertia.masses)
    rest_center = share @ inertia.centers

    if not loop:
        posed = roots[[0, -1]] @ np.einsum("k,fkij->fij", share, poses[[0, -1]])
        stride = posed[1, :3, 3] - posed[0, :3, 3]
        return RootMotion(dict(zip(sorted(animation), roots)), stride, roots[-1], False)

    # Close the cycle. Looping clips usually leave out the keyframe at t = duration.
    net = roots[-1]
    if times[-1] - times[0] < duration - 1e-6:
        net = net @ se3_exp(_root_step(poses[-1], poses[0], inertia.tensors))
    drift = se3_log(net)
    if np.linalg.norm(drift[:3]) > 0.9 * np.pi:
        warnings.warn(
            "The body turns by almost half a revolution per cycle, so the direction "
            "of the loop correction is ambiguous.",
            UserWarning,
        )

    # A periodic shape gives g(t + T) = net @ g(t), so the drift comes off on the left
    phase = (times - times[0]) / duration
    roots = se3_exp(-phase[:, None] * drift) @ roots

    # The starting pose is arbitrary: match the mean orientation and center to the rest
    mean_pose = np.einsum("k,fkij->ij", share, roots[:, None] @ poses) / len(times)
    U, _, Vt = np.linalg.svd(mean_pose[:3, :3])
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    align = np.eye(4)
    align[:3, :3] = (U @ flip @ Vt).T
    align[:3, 3] = rest_center - align[:3, :3] @ mean_pose[:3, 3]

    roots = align @ roots
    net = align @ net @ _inverse(align)
    stride = net[:3, :3] @ rest_center + net[:3, 3] - rest_center
    return RootMotion(dict(zip(sorted(animation), roots)), stride, net, True)
