# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporaire.
"""

import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.transform import from_bounds
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import matplotlib.pyplot as plt
import cmocean
import tempfile
pathway = "/homelocal/calculs/zuffinetti_gui/Code_python" #pathway to 'Code_python' folder

# Inputs ----------------------------------------------------------------------
original_file = f'{pathway}/Input_data/Africa/Raw_data/GroundwaterProductivity/xyzASCII_gwprod_v1.txt'#original file in ASCII to convert in TIFF
final_raster = f'{pathway}/Input_data/Africa/Rasterized_data/Transmissivity.tif' # Choose where and how you want to save the final raster file as a .tif file with your new extent and new resolution
final_array = f'{pathway}/Input_data/Africa/Array_data/Transmissivity.txt' # Choose where and how you want to save the final array file as a .txt file with your new extent and new resolution
final_figure = f"{pathway}/Input_data/Africa/Figure/Transmissivity_Africa.png" # Choose where and how you want to save the final figure file as a .png file
xmin = -20.1 #New spatial extent, longitude min in degree
ymin = -37.1 #New spatial extent, latitude min in degree
xmax = 53.9 #New spatial extent, longitude max in degree
ymax = 39.9 #New spatial extent, latitude max in degree
new_resolution = 0.25  #New resolution, in degree
# Step 0 : Add the offset that is coming from the input data ------------------
offset_lon = 0
offset_lat = -0.25
ymin +=offset_lat
ymax +=offset_lat
xmin +=offset_lon
xmax +=offset_lon

# Step 1: convert ASCII to CSV ------------------------------------------------

array = np.loadtxt(original_file, skiprows=1, dtype='str') # first row is the header
array[:,2] = np.where(array[:,2] == 'VH', 8.7e-3,
                      (np.where(array[:,2] == 'H', 3.2e-3,
                                (np.where(array[:,2] == 'M', 3.5e-4,
                                          (np.where(array[:,2] == 'LM', 8.7e-5,
                                                    (np.where(array[:,2] == 'L', 3.5e-5,
                                                              (np.where(array[:,2] == 'VL', 3.5e-6,np.nan)))))))))))

# Step 2: Read data into a pandas DataFrame -----------------------------------
df = pd.DataFrame(array, columns=['x', 'y', 'z'])
df['x'] = df['x'].astype(float)
df['y'] = df['y'].astype(float)
df['z'] = df['z'].astype(float)

# Step 3: Create a grid -------------------------------------------------------
x_unique = np.sort(df['x'].unique())
y_unique = np.sort(df['y'].unique())
x_res = x_unique[1] - x_unique[0]
y_res = y_unique[1] - y_unique[0]

# Step 3: Create a grid -------------------------------------------------------
z_grid = np.full((len(y_unique), len(x_unique)), np.nan)

# Step 4: Create a 2D array to hold the Z values with nan values --------------
for row in df.itertuples():
    x_idx = np.where(x_unique == row.x)[0][0]
    y_idx = np.where(y_unique == row.y)[0][0]
    z_grid[y_idx, x_idx] = row.z



# Step 5: Write the raster to a temporary file --------------------------------
with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmpfile:
    temp_raster_path = tmpfile.name  # This will give you the path to the temporary file
    transform = from_origin(x_unique[0] - x_res / 2, y_unique[-1] + y_res / 2, x_res, y_res)
    
    with rasterio.open(
        temp_raster_path,
        'w',
        driver='GTiff',
        height=z_grid.shape[0],
        width=z_grid.shape[1],
        count=1,
        dtype=z_grid.dtype,
        crs='+proj=latlong',
        transform=transform,
    ) as dst:
        dst.write(z_grid, 1)

#Step 6: set a new spatial extent and resolution and save the final raster as .tif------------------------------
def modify_raster(input_path, output_path, new_extent, new_resolution):
    with rasterio.open(input_path) as src:
        # Read the original data
        data = src.read(1)
        
        # Get the current transform and CRS
        src_transform = src.transform
        src_crs = src.crs
        
        # Calculate the new transform based on the new extent and resolution
        new_width = int((new_extent[2] - new_extent[0]) / new_resolution)
        new_height = int((new_extent[3] - new_extent[1]) / new_resolution)
        
        # Calculate the new transform for the target raster
        transform = from_bounds(*new_extent, new_width, new_height)

        # Reproject the data to the new extent and resolution
        new_data = np.empty((new_height, new_width), dtype=np.float32)

        reproject(
            source=data,
            destination=new_data,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=transform,
            dst_crs=src_crs,
            resampling=Resampling.nearest
        )
        new_data[new_data <= 0] = np.nan
        new_data = np.flip(new_data,0)
        # Write the reprojected data to a new raster file
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=new_height,
            width=new_width,
            count=1,
            dtype=new_data.dtype,
            crs=src_crs,
            transform=transform,
        ) as dst:
            dst.write(new_data, 1)


input_raster = temp_raster_path
new_extent = (xmin, ymin, xmax, ymax)  # Define your new extent


modify_raster(input_raster, final_raster, new_extent, new_resolution)

# Step 6.5: Adjust the georeferencing to remove the offset ---------------

def modify_raster_georef_only(input_path, output_path, new_extent):
    with rasterio.open(input_path) as src:
        # Read metadata but do not modify pixel values
        meta = src.meta.copy()
        transform = from_bounds(*new_extent, src.width, src.height)
        meta.update({"transform": transform})

        # Read the data into memory before closing the file
        data = src.read()

    # Now reopen in write mode (previous file is fully closed)
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(data)

ymin -=offset_lat
ymax -=offset_lat
xmin -=offset_lon
xmax -=offset_lon
new_extent = (xmin, ymin, xmax, ymax)  # Shift latitude down
modify_raster_georef_only(final_raster, final_raster, new_extent)

# Step 7: saving as an array --------------------------------------------------
with rasterio.open(final_raster) as T:
    T_arr = T.read(1)
    

np.savetxt(final_array, T_arr)

# Step 8: Visualization -------------------------------------------------------     

# remove madagascar
contour = np.loadtxt(f"{pathway}/Input_data/Africa/Array_data/Hbs.txt", dtype=np.float32)
contour[~np.isnan(contour)] = 1 
T_arr = T_arr*contour

unique = np.unique(T_arr)
for i in range(len(unique)):
    T_arr[T_arr == unique[i]] = i*2

import cartopy.crs as ccrs
import cartopy.feature as cfeature

fz =15 #font size
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={'projection': ccrs.PlateCarree()})

# Add OpenStreetMap layout

ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='gray',edgecolor='black',linewidth = 1,alpha=0.2)
ax.add_feature(cfeature.OCEAN, facecolor='white',edgecolor='black',linewidth = 1)
ax.add_feature(cfeature.BORDERS, linestyle='-', edgecolor='black',linewidth = 1)

# Plot matrix
start = 0.1  # Start at 10% of the colormap
end = 1    # End at 100% of the colormap
cmap = cmocean.cm.ice_r
truncated_cmap = cmap(np.linspace(start, end, cmap.N))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('truncated_cmap', truncated_cmap) #create a truncated colorbar to prevent to extrem colors

im = ax.imshow(T_arr, extent=[xmin, xmax, ymin, ymax], transform=ccrs.PlateCarree(), cmap=cmap, origin='upper')


# Define labels
ax.set_xticks([int(xmin), int(xmin+0.25*(xmax-xmin)), int(xmin+0.5*(xmax-xmin)), int(xmin+0.75*(xmax-xmin)), int(xmin+1*(xmax-xmin))])  # longitude
ax.set_yticks([int(ymin), int(ymin+0.25*(ymax-ymin)), int(ymin+0.5*(ymax-ymin)), int(ymin+0.75*(ymax-ymin)), int(ymin+1*(ymax-ymin))])  # latitude
ax.set_xticklabels([str(int(xmin)), str(int(xmin+0.25*(xmax-xmin))), str(int(xmin+0.5*(xmax-xmin))), str(int(xmin+0.75*(xmax-xmin))), str(int(xmin+1*(xmax-xmin)))],fontsize = fz)  # Labels for longitudes
ax.set_yticklabels([str(int(ymin)), str(int(ymin+0.25*(ymax-ymin))), str(int(ymin+0.5*(ymax-ymin))), str(int(ymin+0.75*(ymax-ymin))), str(int(ymin+1*(ymax-ymin)))],fontsize = fz)  # Labels for latitudes

ax.set_xlabel("Longitude (°)",fontsize = fz)
ax.set_ylabel("Latitude (°)",fontsize = fz)

plt.savefig(final_figure)
plt.show()

