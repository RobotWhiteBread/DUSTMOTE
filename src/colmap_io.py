"""Minimal, dependency-light reader for COLMAP binary models."""

from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np

CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        elif self.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        else:
            raise ValueError(f"Unsupported COLMAP camera model: {self.model}")
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


@dataclass
class ImagePose:
    id: int
    qvec: np.ndarray  # [w, x, y, z]
    tvec: np.ndarray  # [tx, ty, tz]
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray

    def R(self) -> np.ndarray:
        w, x, y, z = self.qvec
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)

    def world_to_cam(self) -> np.ndarray:
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = self.R()
        w2c[:3, 3] = self.tvec
        return w2c

    def camera_center(self) -> np.ndarray:
        return -self.R().T @ self.tvec


def _read_next_bytes(fid, num_bytes, fmt):
    data = fid.read(num_bytes)
    return struct.unpack("<" + fmt, data)


def read_cameras_binary(path: Path) -> dict[int, Camera]:
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            model_name, num_params = CAMERA_MODELS[model_id]
            params = np.array(_read_next_bytes(fid, 8 * num_params, "d" * num_params), dtype=np.float64)
            cameras[cam_id] = Camera(cam_id, model_name, width, height, params)
    return cameras


def read_images_binary(path: Path) -> dict[int, ImagePose]:
    images = {}
    with open(path, "rb") as fid:
        num_reg_images = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = props[8]
            chars = []
            while True:
                c = fid.read(1)
                if c == b"\x00" or not c:
                    break
                chars.append(c)
            name = b"".join(chars).decode("utf-8")
            num_points2D = _read_next_bytes(fid, 8, "Q")[0]
            if num_points2D > 0:
                raw = fid.read(24 * num_points2D)
                unpacked = struct.unpack("<" + "ddq" * num_points2D, raw)
                xys = np.column_stack([unpacked[0::3], unpacked[1::3]]).astype(np.float64)
                p3d_ids = np.array(unpacked[2::3], dtype=np.int64)
            else:
                xys = np.zeros((0, 2), dtype=np.float64)
                p3d_ids = np.zeros((0,), dtype=np.int64)
            images[image_id] = ImagePose(image_id, qvec, tvec, camera_id, name, xys, p3d_ids)
    return images


def read_points3D_binary(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (xyz [N,3], rgb [N,3] uint8, errors [N], track_lengths [N])."""
    with open(path, "rb") as fid:
        num_points = _read_next_bytes(fid, 8, "Q")[0]
        xyz = np.empty((num_points, 3), dtype=np.float32)
        rgb = np.empty((num_points, 3), dtype=np.uint8)
        errors = np.empty((num_points,), dtype=np.float64)
        track_lens = np.empty((num_points,), dtype=np.int32)
        for i in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            xyz[i] = props[1:4]
            rgb[i] = props[4:7]
            errors[i] = props[7]
            track_len = _read_next_bytes(fid, 8, "Q")[0]
            track_lens[i] = track_len
            fid.seek(8 * track_len, 1)
    return xyz, rgb, errors, track_lens


def load_colmap_model(sparse_dir: Path):
    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")
    xyz, rgb, errors, track_lens = read_points3D_binary(sparse_dir / "points3D.bin")
    return cameras, images, xyz, rgb, errors, track_lens