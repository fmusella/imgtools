import os
import numpy as np
import h5py
from scipy import ndimage
from scipy.spatial import cKDTree
from ...cte import ChromatinTracingExperiment

docstring = """ Measure the signed distance of each spot to the surface of a nuclear body.
The body is the union of its voxels, and the distance is taken to the closest surface.
It is positive outside the body, negative inside, in the units of the coordinates (um). """

required_keys = {
    'bodies_file': {'type': str},
    'body': {'type': str}
}

def run(cellID: str, cte: ChromatinTracingExperiment, config: dict, feat_arr: np.ndarray, _) -> np.ndarray:
    """ Calculate the signed distance of each spot to the surface of the provided nuclear body.
    
    The body is the union of its voxels, and the distance goes from the exact spot position to the
    closest surface, whatever the number of separate bodies in the image.
    It is > 0 outside the body and < 0 inside.
    
    Loci without spots, and all the loci of a cell where the body has no voxels, are left as NaN.
    
    If two or more spots are mapped to the same domain, the average of the values is taken.

    Args:
        cellID (str)
        cte (ChromatinTracingExperiment)
        config (dict): configuration dictionary with the following keys:
            - 'bodies_file' (str): path to the HDF5 file containing the bodies data. It must have:
                * the attribute 'resolution', the voxel size in the units of the CTE coordinates
                  (one number for cubic voxels, or three numbers for x, y, z),
                * '<cellID>/origin', in voxels, so that voxel index = round(xyz / resolution - origin),
                * '<cellID>/<body>/bimage', the binary image of the body, with axes x, y, z
            - 'body' (str): name of the body to use
        feat_arr (np.ndarray): initialized nan-valued array of shape (n_domains, n_traces) to store the feature values
        _*: not used, just to match the function signature

    Returns:
        (np.ndarray): updated array of shape (n_domains, n_traces) with the feature values
    """
    
    # Unpack the config dictionary
    bodies_h5_file = config['bodies_file']
    body = config['body']
    
    # Check that the Bodies file exists
    if not os.path.isfile(bodies_h5_file):
        raise ValueError(f"The Bodies file {bodies_h5_file} does not exist.")
    
    # Get the Bodies HDF5 file, raise an error if h5py can't open it
    try:
        bodies_h5 = h5py.File(bodies_h5_file, 'r')
    except Exception as e:
        raise ValueError(f"Error opening the Bodies file as HDF5 file: {e}")
    
    # Make sure the cell is in the HDF5 file
    if cellID not in bodies_h5:
        raise ValueError(f"Cell {cellID} not found in the Bodies HDF5 file")
    
    # Make sure the body is in the HDF5 file
    if body not in bodies_h5[cellID]:
        raise ValueError(f"Body {body} not found in the Bodies HDF5 file for cell {cellID}")
    
    # Get the body data for the cell:
    #    1) res (float or np.ndarray[3]) - voxel resolution of the image
    #    2) origin (np.ndarray[3]) - XYZ origins of the body's bounding box, in unit of voxels
    #    3) image (np.ndarray) - binary image of the body
    res = bodies_h5.attrs['resolution']
    origin = bodies_h5[cellID]['origin'][:]  # shape (3,)
    image = bodies_h5[cellID][body]['bimage'][:].astype(int)  # shape (n_x, n_y, n_z)
    
    # Close the HDF5 file
    bodies_h5.close()
    
    # If there are no body voxels, return the array as it is
    if not image.any():
        return feat_arr
    
    # Use one voxel size per axis, also if the resolution is a single number
    res = np.broadcast_to(np.asarray(res, dtype=float), (3,))
    # Collect once the voxels on both sides of the body surface
    surface = _surface_voxels(image, origin, res)
    
    # Get the cell data in dictionary format
    cell_data = cte.get_data(cellID)
    
    # Get the traceID hash table to map traces to their position in the array
    traceID_hash = cte.get_trace_hashmap(cellID)
    
    # Get the index and its hash table
    index = cte.index
    index_hash = index.get_index_hashmap()

    # Initialize a dictionary to store the feature values for each domain (we will then take the average)
    feat_per_domain = {}
    
    for chrom in cell_data:        
        for traceID in cell_data[chrom]:
            
            # Get the position of the trace in the array using the hash tables
            i_trace = traceID_hash[chrom][traceID]
            
            for spotID in cell_data[chrom][traceID]:
                
                # Unpack the spot data
                spot_data = cell_data[chrom][traceID][spotID]
                x, y, z = spot_data['x'], spot_data['y'], spot_data['z']
                start, end = spot_data['start'], spot_data['end']
                
                # Calculate the signed distance to the surface of the body
                point = np.array([x, y, z], dtype=float)
                dist = _signed_surface_distance(point, image, origin, res, surface)
                
                # Get the position of the spot in the array using the hash tables
                i_domain = index_hash[(chrom, start, end)]
                assert len(i_domain) == 1, f"Error: multiple domains found for {chrom}, {start}, {end}"
                i_domain = i_domain[0]
                
                # Initialize the list of values for this domain if necessary
                if (i_domain, i_trace) not in feat_per_domain:
                    feat_per_domain[(i_domain, i_trace)] = []
                
                # Add the distance value to the dictionary of values for this domain
                feat_per_domain[(i_domain, i_trace)].append(dist)
    
    
    # Compute the average of the values for each domain and add them to the feature array
    for (i_domain, i_trace), vals in feat_per_domain.items():
        feat_arr[i_domain, i_trace] = np.nanmean(vals)
    
    return feat_arr


def _surface_voxels(image: np.ndarray, origin: np.ndarray, res: np.ndarray) -> dict:
    """ Find the two layers of voxels that touch the surface of a body, one on each side.
    
    The surface of the body lies between these two layers. One slice of an image:

        . . . . . . .
        . . o o o . .       #  body edge: body voxels that touch the background
        . o # # # o .       o  background edge: background voxels that touch the body
        . o # x # o .       x  rest of the body
        . o # # # o .       .  rest of the background
        . . o o o . .
        . . . . . . .

    Two voxels touch if they share a face, not just an edge or a corner.

    Args:
        image (np.ndarray): binary image of the body, shape (n_x, n_y, n_z)
        origin (np.ndarray): (3,) position of the image, in voxels: voxel index = round(xyz / res - origin)
        res (np.ndarray): (3,) voxel size along x, y, z

    Returns:
        (dict): 'body_edge' and 'background_edge', each with a tuple (centres, tree):
            - centres (np.ndarray): (n, 3) x, y, z coordinates of the voxel centres, in the units of res
            - tree (cKDTree): search tree of the same centres, to find quickly those close to a point
    """
    # Add one layer of background all around the image.
    # If the body is cut by the border of the image, it then has a surface there too.
    padded = np.pad(image.astype(bool), 1)
    
    # Count as neighbours only the 6 voxels that share a face
    face_neighbours = ndimage.generate_binary_structure(3, 1)
    
    # Erosion removes the outermost layer of the body.
    # The voxels it removed (in the body, but not in the eroded body) are the body edge.
    eroded = ndimage.binary_erosion(padded, face_neighbours)
    body_edge = padded & ~eroded
    
    # Dilation adds one layer around the body.
    # The voxels it added (in the dilated body, but not in the body) are the background edge.
    dilated = ndimage.binary_dilation(padded, face_neighbours)
    background_edge = dilated & ~padded
    
    surface = {}
    for name, layer in [('body_edge', body_edge), ('background_edge', background_edge)]:
        
        # Get the indices of the voxels in the layer, shape (n, 3).
        # The padding moved all the indices up by 1, so subtract it to go back to the original image.
        voxels = np.argwhere(layer) - 1
        
        # Convert the indices to x, y, z coordinates
        centres = (voxels + origin) * res
        
        # A layer has thousands of voxels, and we will need the closest ones for each spot of the cell.
        # A KD-tree organizes the centres by position, so it finds the closest ones to a point quickly,
        # without calculating the distance to all of them.
        tree = cKDTree(centres)
        
        surface[name] = (centres, tree)
    
    return surface


def _signed_surface_distance(point: np.ndarray, image: np.ndarray, origin: np.ndarray, res: np.ndarray, surface: dict) -> float:
    """ Distance from a point to the surface of a body: positive outside the body, negative inside.
    
    Voxels are treated as boxes, not as points, so the distance is to the faces of the voxels.
    
    Example along one axis, with voxels of 0.1. The body has 3 voxels, with centres 0.5, 0.6, 0.7,
    so it goes from 0.45 to 0.75:
        - point 0.30 is outside. The surface is at 0.45, so the distance is +0.15.
          In the code: the closest body voxel has centre 0.5, and 0.5 - 0.30 - 0.05 (half voxel) = 0.15
        - point 0.58 is inside. The closest side is at 0.45, so the distance is -0.13.
          In the code: the closest background voxel has centre 0.4, and 0.58 - 0.4 - 0.05 = 0.13

    Args:
        point (np.ndarray): (3,) x, y, z coordinates of the point
        image, origin, res: same as in _surface_voxels
        surface (dict): output of _surface_voxels

    Returns:
        (float): signed distance, in the units of the coordinates
    """
    # Find the voxel that contains the point.
    # In units of voxels the centres are whole numbers, so rounding gives the closest centre along each axis.
    voxel = np.rint(point / res - origin).astype(int)
    
    # The point is inside the body if that voxel belongs to the body.
    # A point out of the image is always outside.
    in_image = np.all(voxel >= 0) and np.all(voxel < image.shape)
    inside = in_image and image[tuple(voxel)] > 0
    
    # The surface is where the body meets the background. To reach it, a point inside the body has to go
    # to the closest background voxel, and a point outside has to go to the closest body voxel.
    if inside:
        centres, tree = surface['background_edge']
    else:
        centres, tree = surface['body_edge']
    
    # Find the distance to the closest voxel centre
    nearest_centre_dist, _ = tree.query(point)
    
    # The voxel with the closest centre may not be the voxel with the closest face, because voxels are
    # boxes (often taller in z than in x, y). So take all the voxels that could have the closest face.
    # A voxel extends from its centre by half of its diagonal at most. So if its centre is farther than
    # the closest centre by more than that, its faces are also farther, and we can ignore it.
    # (1e-9 is a small margin for rounding)
    half_voxel = 0.5 * res
    half_diagonal = np.linalg.norm(half_voxel)
    candidates = tree.query_ball_point(point, nearest_centre_dist + half_diagonal + 1e-9)
    
    # For each candidate, get the distance between the point and the voxel centre along x, y, z
    dist_to_centre_per_axis = np.abs(centres[candidates] - point)
    
    # Along each axis, the face of the voxel is half a voxel closer than its centre.
    # If the result is negative, the point is already level with the voxel along that axis
    # (for example at the same height in z), so there is nothing to travel along it: use 0.
    dist_to_voxel_per_axis = np.maximum(dist_to_centre_per_axis - half_voxel, 0.)
    
    # Combine the three axes (Pythagoras), and keep the closest voxel
    dist_to_voxel = np.sqrt((dist_to_voxel_per_axis ** 2).sum(axis=1))
    dist = dist_to_voxel.min()
    
    # Points inside the body have a negative distance
    if inside:
        return -dist
    return dist
