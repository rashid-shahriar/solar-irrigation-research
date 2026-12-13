# -*- coding: utf-8 -*-
"""
Created on Fri Jan 10 09:05:40 2025

@author: guillaume
"""

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import cmocean
import rasterio
from rasterio.transform import from_origin, from_bounds
from rasterio.enums import Resampling
from rasterio.warp import reproject
import tempfile
pathway = "/homelocal/calculs/zuffinetti_gui/Code_python" #pathway to 'Code_python' folder

# Inputs ----------------------------------------------------------------------
original_file = f'{pathway}/Input_data/Africa/Raw_data/Specific_yield/syield.nc'
final_raster = f'{pathway}/Input_data/Africa/Rasterized_data/Specific_yield.tif' # Choose where and how you want to save the final raster file as a .tif file with your new extent and new resolution    
final_array = f'{pathway}/Input_data/Africa/Array_data/Specific_yield.txt' # Choose where and how you want to save the final array file as a .txt file with your new extent and new resolution
final_figure = f"{pathway}/Input_data/Africa/Figure/Specific_yield_Africa.png" # Choose where and how you want to save the final figure file as a .png file

lon_min = -20.1 #New spatial extent, longitude min in degree
lat_min = -37.1 #New spatial extent, latitude min in degree
lon_max = 53.9 #New spatial extent, longitude max in degree
lat_max = 39.9 #New spatial extent, latitude max in degree
resolution = 0.25  #New resolution, in degree
# Step 0 : Add the offset that is coming from the input data ------------------
offset_lon = 0
offset_lat = 0.25
lat_min +=offset_lat
lat_max +=offset_lat
lon_min +=offset_lon
lon_max +=offset_lon


# Step 1: Open the original netCDF file ---------------------------------------
dataset = nc.Dataset(original_file, 'r')
longitude = dataset.variables['longitude'][:]
latitude = dataset.variables['latitude'][:]
Sy = dataset.variables['sy'][:]
Sy[0:Sy.shape[0]-3] = Sy[2:Sy.shape[0]-1] #setting the offset

    
# Step 2: Convert the original netCDF file into a raster saved in a temporary file ----------------
with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmpfile:
    temp_raster_path = tmpfile.name  # This will give you the path to the temporary file
    transform = from_origin(np.min(longitude), np.max(latitude), longitude[0,1]-longitude[0,0], latitude[1,0]-latitude[0,0]) #lon_min, lat_max, x_resolution, y_resolution of the original .nc dataset
    
    with rasterio.open(
        temp_raster_path,
        'w',
        driver='GTiff',
        height=Sy.shape[0],
        width=Sy.shape[1],
        count=1,
        dtype=Sy.dtype,
        crs='+proj=latlong',
        transform=transform,
    ) as dst:
        dst.write(Sy, 1)
        
#Step 3: set a new spatial extent and resolution and save the final raster as .tif------------------------------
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
new_extent = (lon_min, lat_min, lon_max, lat_max)  # Define your new extent


modify_raster(input_raster, final_raster, new_extent, resolution)

# Step 3.5: Adjust the georeferencing to remove the offset ---------------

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

lat_min -=offset_lat
lat_max -=offset_lat
lon_min -=offset_lon
lon_max -=offset_lon
new_extent = (lon_min, lat_min, lon_max, lat_max)  # Shift latitude down
modify_raster_georef_only(final_raster, final_raster, new_extent)
    
# Step 4: saving as an array --------------------------------------------------

with rasterio.open(final_raster) as Sy:
    Sy_arr = Sy.read(1)
    

np.savetxt(final_array, Sy_arr)

# Step 5: Visualization -------------------------------------------------------     
# remove madagascar
contour = np.loadtxt(f"{pathway}/Input_data/Africa/Array_data/Hbs.txt", dtype=np.float32)
contour[~np.isnan(contour)] = 1 
Sy_arr = Sy_arr*contour

unique = np.unique(Sy_arr)
for i in range(len(unique)):
    Sy_arr[Sy_arr == unique[i]] = i


import cartopy.crs as ccrs
import cartopy.feature as cfeature

fz = 15 #font size
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={'projection': ccrs.PlateCarree()})

# Add OpenStreetMap layout

ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='gray',edgecolor='black',linewidth = 1,alpha=0.2)
ax.add_feature(cfeature.OCEAN, facecolor='white',edgecolor='black',linewidth = 1)
ax.add_feature(cfeature.BORDERS, linestyle='-', edgecolor='black',linewidth = 1)

# Plot matrix
start = 0.1  # Start at 10% of the colormap
end = 1    # End at 100% of the colormap
cmap = cmocean.cm.ice_r
truncated_cmap = cmap(np.linspace(start, end, cmap.N))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('truncated_cmap', truncated_cmap) #create a truncated colorbar to prevent to extrem colors

im = ax.imshow(Sy_arr, extent=[lon_min, lon_max, lat_min, lat_max], transform=ccrs.PlateCarree(), cmap=cmap, origin='upper')


# Define labels
ax.set_xticks([int(lon_min), int(lon_min+0.25*(lon_max-lon_min)), int(lon_min+0.5*(lon_max-lon_min)), int(lon_min+0.75*(lon_max-lon_min)), int(lon_min+1*(lon_max-lon_min))])  # longitude
ax.set_yticks([int(lat_min), int(lat_min+0.25*(lat_max-lat_min)), int(lat_min+0.5*(lat_max-lat_min)), int(lat_min+0.75*(lat_max-lat_min)), int(lat_min+1*(lat_max-lat_min))])  # latitude
ax.set_xticklabels([str(int(lon_min)), str(int(lon_min+0.25*(lon_max-lon_min))), str(int(lon_min+0.5*(lon_max-lon_min))), str(int(lon_min+0.75*(lon_max-lon_min))), str(int(lon_min+1*(lon_max-lon_min)))],fontsize = fz)  # Labels for longitudes
ax.set_yticklabels([str(int(lat_min)), str(int(lat_min+0.25*(lat_max-lat_min))), str(int(lat_min+0.5*(lat_max-lat_min))), str(int(lat_min+0.75*(lat_max-lat_min))), str(int(lat_min+1*(lat_max-lat_min)))],fontsize = fz)  # Labels for latitudes

ax.set_xlabel("Longitude (°)",fontsize = fz)
ax.set_ylabel("Latitude (°)",fontsize = fz)

plt.savefig(final_figure)
plt.show()

