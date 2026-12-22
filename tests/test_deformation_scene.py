import numpy as np
import pytest
import torch
import trimesh

from animgen.animation.clip import AnimationClip
from animgen.animation.deformation import apply_mesh_deformation, ensure_trimesh
from animgen.core.armature import Armature, Bone


def _simple_armature() -> Armature:
    bone = Bone(
        id="root",
        head=(0.0, 0.0, 0.0),
        tail=(0.0, 0.0, 1.0),
    )
    return Armature(bone)


def test_ensure_trimesh_raises_on_empty_scene() -> None:
    empty_scene = trimesh.Scene()
    with pytest.raises(ValueError, match="valid Trimesh"):
        ensure_trimesh(empty_scene)


@pytest.mark.parametrize("method", ["dqs", "lbs"])
def test_apply_mesh_deformation_accepts_scene(method: str) -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    scene = trimesh.Scene(box)
    armature = _simple_armature()
    weights = {"root": np.ones(len(box.vertices), dtype=np.float64)}
    rotations = {"root": np.eye(3, dtype=np.float64)}
    heads = {"root": np.array([0.0, 0.0, 0.0])}

    deformed = apply_mesh_deformation(
        mesh=scene,
        armature=armature,
        global_bone_rotations=rotations,
        global_bone_heads=heads,
        skin_weights=weights,
        method=method,  # type: ignore[arg-type]
    )

    assert isinstance(deformed, trimesh.Trimesh)
    assert len(deformed.vertices) == len(box.vertices)


def test_animation_clip_bake_accepts_scene_and_rejects_none() -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    scene = trimesh.Scene(box)
    armature = _simple_armature()
    clip = AnimationClip(name="test", duration=0.2, armature=armature)
    clip.positions[0.0] = [torch.eye(3, dtype=torch.float32)]
    clip.skin_weights = {"root": np.ones(len(box.vertices), dtype=np.float64)}

    with pytest.raises(ValueError, match="Trimesh must be provided"):
        clip.bake(mesh=None)

    baked = clip.bake(mesh=scene, method="dqs")
    assert len(baked) == 1
    for mesh_frame in baked.values():
        assert isinstance(mesh_frame, trimesh.Trimesh)
