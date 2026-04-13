import open3d as o3d
import numpy as np
from matplotlib import cm

from open3d.visualization import gui, rendering
import numpy as np

import os



def pcd_to_mesh_by_ball_pivoting(pcd):
    # Remove statistical outliers (noise)
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # 3. Estimate normals with a suitable neighborhood size
    distances = pcd.compute_nearest_neighbor_distance()
    avg_dist = np.mean(distances)
    print(f"Average nearest-neighbor distance: {avg_dist:.4f}")
    normal_radius = 3 * avg_dist
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=normal_radius, max_nn=30))

    # Orient normals consistently (assuming sensor at origin for example)
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

    # 4. Perform Ball Pivoting surface reconstruction
    r1 = 1.5 * avg_dist
    radii = [r1, r1 * 2.0, r1 * 4.0]
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii))

    # 5. (Optional) Assign colors to mesh if available
    if pcd.has_colors():
        mesh.vertex_colors = pcd.colors
    return mesh







def pcd_to_mesh_by_poisson(pcd):

    # Remove statistical outliers (noise)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=2.0)
    distances = pcd.compute_nearest_neighbor_distance()
    avg_dist = np.mean(distances)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3*avg_dist, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.array([0,0,0]))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10)
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.01))

    # 2. Compute good normals on the mesh for lighting
    mesh.compute_vertex_normals()

    # 3. Color the mesh by height (z‐axis) to reveal structure
    #    Map z‐values to a blue→red colormap

    # Color by height (z‐axis) without pyplot/tkinter
    verts = np.asarray(mesh.vertices)
    z = verts[:, 2]
    z_min, z_max = z.min(), z.max()
    normed_z = (z - z_min) / (z_max - z_min)
    colors = cm.get_cmap("jet")(normed_z)[:, :3]  
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    # compute edge lengths for each triangle
    verts = np.asarray(mesh.vertices)
    tris  = np.asarray(mesh.triangles)
    long_edge_thresh = 2.5 * avg_dist   # tweak this: anything bridging >2.5×point spacing

    # build a mask: True = keep triangle
    keep = []
    for tri in tris:
        v0, v1, v2 = verts[tri]
        e0 = np.linalg.norm(v0 - v1)
        e1 = np.linalg.norm(v1 - v2)
        e2 = np.linalg.norm(v2 - v0)
        if max(e0, e1, e2) < long_edge_thresh:
            keep.append(True)
        else:
            keep.append(False)

     # Gather indices of triangles that should be removed
    triangles_to_remove = [i for i, k in enumerate(keep) if not k]

    # Remove by index (expects a list of ints)
    mesh.remove_triangles_by_index(triangles_to_remove)
    mesh.remove_unreferenced_vertices()
    return mesh

    #----------------------------------------------



#-----------------------------------
# 1. Load the point cloud
# pcd = o3d.io.read_point_cloud("/data/glim_map/measurement-ms-20250206_test_48F_1.pcd")

input_file = "final_map2.pcd"
pcd = o3d.io.read_point_cloud(input_file)

print(f"Loaded point cloud with {len(pcd.points)} points.")


# # Build both meshes
mesh_bpa     = pcd_to_mesh_by_ball_pivoting(pcd)
mesh_poisson = pcd_to_mesh_by_poisson(pcd)


vis1 = o3d.visualization.Visualizer()
vis1.create_window(window_name="Mesh BPA", width=800, height=600)
opt1 = vis1.get_render_option()
opt1.background_color = np.asarray([1.0, 1.0, 1.0])
opt1.mesh_show_back_face = True
vis1.add_geometry(mesh_bpa)
vis1.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0))
vis1.run()
vis1.destroy_window()

# === Visualizer 2 for mesh_poisson ===
vis2 = o3d.visualization.Visualizer()
vis2.create_window(window_name="Mesh Poisson", width=800, height=600)
opt2 = vis2.get_render_option()
opt2.background_color = np.asarray([1.0, 1.0, 1.0])
opt2.mesh_show_back_face = True
vis2.add_geometry(mesh_poisson)
vis2.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0))
vis2.run()
vis2.destroy_window()



# # 2. Visualize the meshes

# Apply a much larger translation to the meshes to ensure they are not overlapping
# Move mesh_bpa to the left (negative x direction)
mesh_bpa.translate(np.array([-0.0, -10.0, 0.0]))  # Move 10 units to the left

# Move mesh_poisson to the right (positive x direction)
mesh_poisson.translate(np.array([0.0, 10.0, 0.0]))  # Move 10 units to the right


# Color mesh_bpa dark gray
dark_gray = [0.5, 0.5, 0.5]  # RGB values for dark gray
mesh_bpa.paint_uniform_color(dark_gray)


# Create the visualizer
vis = o3d.visualization.Visualizer()
vis.create_window(window_name="Two Meshes Side by Side", width=1024, height=768)

# Access render options for the visualizer
opt = vis.get_render_option()
opt.background_color = np.asarray([1.0, 1.0, 1.0])  # light gray
# opt.background_color = np.asarray([0.0, 0.0, 0.0])  # light gray

opt.mesh_show_back_face = True
opt.mesh_shade_option = o3d.visualization.MeshShadeOption.Color  # smooth shading

# Add geometry (meshes) to the visualizer
vis.add_geometry(mesh_bpa)
vis.add_geometry(mesh_poisson)

# Add coordinate frame (optional)
vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0))

# Set the camera view to ensure the meshes are not clipped or overlapping in the view
view_control = vis.get_view_control()
view_control.set_front([0, 0, -1])  # Camera facing towards negative Z-axis
view_control.set_lookat([0, 0, 0])  # Focus on the origin
view_control.set_up([0, -1, 0])  # Set the upward direction to negative Y-axis
view_control.set_zoom(0.5)  # Adjust zoom to make sure both meshes are visible

# Run the visualizer and enable interaction
vis.run()

# After interaction, close the window
vis.destroy_window()




# Create the visualizer

# Get base name and create output name
base_name = os.path.splitext(os.path.basename(input_file))[0]  # e.g., "final_map2"
output_poisson_file = base_name + "_poisson.ply"
o3d.io.write_triangle_mesh(output_poisson_file, mesh_poisson, write_vertex_normals=True, write_vertex_colors=True)
print(f"Saved mesh to {output_poisson_file}")


output_bpa_file = base_name + "_bpa.ply"
o3d.io.write_triangle_mesh(output_bpa_file, mesh_bpa, write_vertex_normals=True, write_vertex_colors=True)
print(f"Saved mesh to {output_bpa_file}")


