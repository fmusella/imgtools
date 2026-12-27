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
    """ Voxels on both sides of the surface of a binary body image.
    
    The body is the union of its voxels, each a box of size res centred on its voxel centre.
    Its surface is made of the faces shared by a body voxel and a background voxel (face neighbours).
    The image is padded with one background voxel, so a body cut by the crop is closed at the crop edge.

    Args:
        image (np.ndarray): binary image of the body, shape (n_x, n_y, n_z)
        origin (np.ndarray): (3,) origin of the image, in voxels (voxel index = xyz / res - origin)
        res (np.ndarray): (3,) voxel size along x, y, z

    Returns:
        (dict): {'inner': (centres, tree), 'outer': (centres, tree)}, centres in physical units, shape (n, 3),
            'inner' = body voxels with a background face neighbour, 'outer' = background voxels with a body face neighbour
    """
    img = np.pad(image.astype(bool), 1)
    conn = ndimage.generate_binary_structure(3, 1)
    sides = {'inner': img & ~ndimage.binary_erosion(img, conn),
             'outer': ~img & ndimage.binary_dilation(img, conn)}
    surface = {}
    for side, mask in sides.items():
        # Remove the padding, then convert voxel indices to physical coordinates
        centres = (np.argwhere(mask) - 1 + origin) * res
        surface[side] = (centres, cKDTree(centres))
    return surface

def _signed_surface_distance(point: np.ndarray, image: np.ndarray, origin: np.ndarray, res: np.ndarray, surface: dict) -> float:
    """ Signed distance from a point to the surface of the voxelised body: > 0 outside, < 0 inside.
    
    The point is inside if the voxel it falls in, rint(point / res - origin), is a body voxel.
    The distance is exact for the union of voxel boxes: the minimum point-to-box distance over the
    boxes on the other side of the surface. The KD-tree on the box centres limits the boxes to test:
    a box can beat the nearest centre only if its centre is closer than that plus half the voxel diagonal.

    Args:
        point (np.ndarray): (3,) x, y, z coordinates of the point, in physical units
        image, origin, res: as in _surface_voxels
        surface (dict): output of _surface_voxels

    Returns:
        (float): signed distance, in physical units
    """
    ijk = np.rint(point / res - origin).astype(int)
    inside = bool(np.all(ijk >= 0) and np.all(ijk < image.shape) and image[tuple(ijk)])
    centres, tree = surface['outer'] if inside else surface['inner']
    d_centre, _ = tree.query(point)
    half = 0.5 * res
    candidates = tree.query_ball_point(point, d_centre + np.linalg.norm(half) + 1e-9)
    gap = np.maximum(np.abs(centres[candidates] - point) - half, 0.)
    dist = np.sqrt((gap ** 2).sum(axis=1)).min()
    return -dist if inside else dist
