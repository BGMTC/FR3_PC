import open3d as o3d
import numpy as np

STL_PATH1 = "Brackets/1bracket"
STL_PATH2 = "Brackets/2bracket(curved)"
STL_PATH3 = "Brackets/3bracket(planar)"
STL_PATH4 = "Brackets/4bracket(sidestay)"

MODEL_SAMPLE_POINTS = 20000
VOXEL_MODEL = 0.003

for STL_PATH in [STL_PATH1, STL_PATH2, STL_PATH3, STL_PATH4]:
    mesh = o3d.io.read_triangle_mesh(STL_PATH + ".STL")
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_poisson_disk(MODEL_SAMPLE_POINTS)
    pcd = pcd.voxel_down_sample(VOXEL_MODEL)

    # Apply your fixed flip transform (so future runs use same coordinate frame)
    Rfix_model = np.array([[1,  0,  0, 0],
                        [0, -1,  0, 0],
                        [0,  0, -1, 0],
                        [0,  0,  0, 1]], float)
    pcd.transform(Rfix_model)

    # Visualise
    o3d.visualization.draw_geometries([pcd])
    o3d.io.write_point_cloud(f"{STL_PATH}.pcd", pcd)