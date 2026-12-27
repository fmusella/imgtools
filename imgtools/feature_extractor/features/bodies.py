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
    
    # Add one layer of background voxels all around the image.
    # We need it when a body reaches the border of the image: there are no voxels beyond the border,
    # so the function below would not see where the body ends there.
    # The new layer shifts all voxel indices by +1 (the old voxel 0 is now voxel 1),
    # so we subtract 1 from the origin to keep every voxel at the same x, y, z position.
    image = np.pad(image, 1)
    origin = origin - 1
    
    # Get two contours, which are next to each other (voxels touch if they share a face, connectivity=1):
    #   - body contour: the outermost voxels of the body
    #   - background contour: the first voxels just outside the body
    #
    #     . . . . . . . . .
    #     . . . o o o . . .      #  body contour
    #     . . o # # # o . .      x  rest of the body
    #     . o # x x x # o .      o  background contour
    #     . o # x x x # o .      .  rest of the background
    #     . . o # # # o . .
    #     . . . o o o . . .
    #     . . . . . . . . .
    #
    # The surface of the body is the border between # and o.
    body_contour = find_boundaries(image, connectivity=1, mode='inner')
    background_contour = find_boundaries(image, connectivity=1, mode='outer')
    
    # Convert the voxel indices of each contour to x, y, z coordinates, shape (n_voxels, 3).
    # These are the centers of the contour voxels, not the center of the body.
    body_contour_xyz = (np.argwhere(body_contour) + origin) * res
    background_contour_xyz = (np.argwhere(background_contour) + origin) * res
    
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
                
                # Find the voxel that contains the spot, and check if it belongs to the body
                # (a spot can also be outside the image, and then it is not in the body)
                point = np.array([x, y, z])
                voxel = np.rint(point / res - origin).astype(int)
                in_image = np.all(voxel >= 0) and np.all(voxel < image.shape)
                in_body = in_image and image[tuple(voxel)]
                
                # Measure to the contour that lies just across the surface:
                #   - a spot outside goes to the closest body voxel: the surface is where the body starts
                #   - a spot in the body goes to the closest background voxel: the surface is where the body ends
                #     (the body contour would be wrong here: the spot would stop at the inner side of the
                #     contour voxel, one voxel before the surface)
                if in_body:
                    dist = - _distance_to_contour(point, background_contour_xyz, res)
                else:
                    dist = _distance_to_contour(point, body_contour_xyz, res)
                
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


def _distance_to_contour(point: np.ndarray, contour_xyz: np.ndarray, res: float | np.ndarray) -> float:
    """ Distance from a point to the closest voxel of a contour, measured to the face of the voxel.

    The distance is to the face of the voxel, not to its center: the surface of the body is at the face,
    which is half a voxel closer. It is calculated along x, y, z separately, and then combined.

    Example along x: voxel size 0.1, spot at 0.30, voxel center at 0.50

        spot                face      center      face
         |                   |          |          |
        0.30                0.45       0.50       0.55

         |<----- 0.15 ------>|<- 0.05 ->|
         |<----------- 0.20 ----------->|

        distance to the center = 0.20, minus half a voxel (0.05) = 0.15, the distance to the face

    Example along z: voxel size 0.25, spot at 1.00, voxel center at 1.05

        The voxel goes from 0.925 to 1.175, so the spot is already within its height.
        distance to the center = 0.05, minus half a voxel (0.125) = -0.075, which is negative:
        there is no distance to cover along z, so it is set to 0

    Together (same y): sqrt(0.15^2 + 0^2) = 0.15

    Args:
        point (np.ndarray): (3,) x, y, z coordinates of the point
        contour_xyz (np.ndarray): (n_voxels, 3) x, y, z coordinates of the centers of the contour voxels
        res (float or np.ndarray[3]): voxel size

    Returns:
        (float): distance to the closest voxel of the contour (never negative, run() adds the sign)
    """
    # Distance from the point to the center of each voxel, along x, y, z
    dist_to_center = np.abs(contour_xyz - point)
    
    # Subtract half a voxel to reach the face, and set negative values to 0 (see the examples above)
    dist_to_face = np.maximum(dist_to_center - res / 2, 0)
    
    # Combine the three axes, and take the closest voxel
    return np.sqrt((dist_to_face ** 2).sum(axis=1)).min()
