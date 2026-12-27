import os
import numpy as np
import h5py
from skimage.segmentation import find_boundaries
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
    image = bodies_h5[cellID][body]['bimage'][:].astype(bool)  # shape (n_x, n_y, n_z)
    
    # Close the HDF5 file
    bodies_h5.close()
    
    # If there are no body voxels, return the array as it is
    if not image.any():
        return feat_arr
    
    # Add one layer of background voxels around the image, so that a body cut by the image border
    # has a surface there too. The image now starts one voxel earlier, so the origin moves by -1.
    image = np.pad(image, 1)
    origin = origin - 1
    
    # Get the voxels on the two sides of the body surface (connectivity=1: voxels touch if they share a face)
    body_contour = find_boundaries(image, connectivity=1, mode='inner')  # body voxels that touch the background
    background_contour = find_boundaries(image, connectivity=1, mode='outer')  # background voxels that touch the body
    
    # Convert them to the x, y, z coordinates of the voxel centers, shape (n_voxels, 3)
    body_centers = (np.argwhere(body_contour) + origin) * res
    background_centers = (np.argwhere(background_contour) + origin) * res
    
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
                
                # Find the voxel of the image that contains the spot, and whether it is a body voxel
                point = np.array([x, y, z])
                voxel = np.rint(point / res - origin).astype(int)
                in_image = np.all(voxel >= 0) and np.all(voxel < image.shape)
                inside = in_image and image[tuple(voxel)]
                
                # Calculate the signed distance to the surface of the body:
                # from inside, the surface is where the background starts; from outside, where the body starts
                if inside:
                    dist = - _distance_to_voxels(point, background_centers, res)
                else:
                    dist = _distance_to_voxels(point, body_centers, res)
                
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


def _distance_to_voxels(point: np.ndarray, centers: np.ndarray, res: float | np.ndarray) -> float:
    """ Distance from a point to the closest of the given voxels, measured to the face of the voxel.
    
    Example along one axis, with voxels of 0.1 and a body from 0.45 to 0.75 (centers 0.5, 0.6, 0.7):
        - point 0.30 is outside. The closest body voxel has center 0.5:
          0.20 to the center, minus 0.05 (half voxel) = 0.15
        - point 0.58 is inside. The closest background voxel has center 0.4:
          0.18 to the center, minus 0.05 (half voxel) = 0.13

    Args:
        point (np.ndarray): (3,) x, y, z coordinates of the point
        centers (np.ndarray): (n_voxels, 3) x, y, z coordinates of the voxel centers
        res (float or np.ndarray[3]): voxel size

    Returns:
        (float): distance to the closest voxel
    """
    # Distance to each voxel along x, y, z: the face is half a voxel closer than the center.
    # It is 0 along an axis if the point is level with the voxel (e.g. at the same height in z).
    d = np.maximum(np.abs(centers - point) - res / 2, 0)
    
    # Combine the three axes, and take the closest voxel
    return np.sqrt((d ** 2).sum(axis=1)).min()
