import numpy as np
import open3d as o3d


def read_ply(path):
    pcd = o3d.io.read_point_cloud(str(path))

    return np.asarray(pcd.points, dtype=np.float64)


def write_ply(path, points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    o3d.io.write_point_cloud(str(path), pcd)
