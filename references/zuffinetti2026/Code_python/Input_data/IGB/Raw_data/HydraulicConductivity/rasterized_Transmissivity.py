# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporaire.
"""

import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.transform import from_bounds
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import matplotlib.pyplot as plt
import cmocean
pathway = "/homelocal/calculs/zuffinetti_gui/Code_python" #pathway to 'Code_python' folder

# Initialization --------------------------------------------------------------
original_file = f'{pathway}/Input_data/IGB/Raw_data/Aquifer_thickness/Data_from_Solar_project/supertypologies_v1.shp'#original file in TIFF
final_raster = f'{pathway}/Input_data/IGB/Rasterized_data/Transmissivity.tif' # Choose where and how you want to save the final raster file as a .tif file with your new extent and new resolution
final_array = f'{pathway}/Input_data/IGB/Array_data/Transmissivity.txt' # Choose where and how you want to save the final array file as a .txt file with your new extent and new resolution
final_figure = f"{pathway}/Input_data/IGB/Figure/Transmissivity_IGB.png" # Choose where and how you want to save the final figure file as a .png file

xmin = 72.05 #New spatial extent, longitude min in degree
ymin = 21.05 #New spatial extent, latitude min in degree
xmax = 96.95 #New spatial extent, longitude max in degree
ymax = 33.95 #New spatial extent, latitude max in degree
new_resolution = 0.1  #New resolution, in degree


# Step 1 : Open shapefile -----------------------------------------------------
shapefile = gpd.read_file(original_file)

# Step 2 : convert to raster the appropriate feature --------------------------
feature = "supertypID"
shapefile[feature] = shapefile[feature].astype(int)

width = int((xmax - xmin) / new_resolution)
height = int((ymax - ymin) / new_resolution)

transform = rasterio.transform.from_bounds(xmin, ymin, xmax, ymax, width, height)

shapes = ((geom, value) for geom, value in zip(shapefile.geometry, shapefile[feature]))
k = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, all_touched=True, dtype=rasterio.float32)
k[k == 0] = np.nan
k[k == 1] = 25.5/(3600*24)
k[k == 2] = 50/(3600*24)
k[k == 3] = 60/(3600*24)
k[k == 4] = 17.5/(3600*24)
k[k == 5] = 40/(3600*24)
k[k == 6] = 10.5/(3600*24)
k[k == 7] = 5.5/(3600*24)
k[k == 8] = 1/(3600*24)

shapefile_path = f'{pathway}/Input_data/IGB/Raw_data/Aquifer_thickness/Data_from_Solar_project/combined_SY_wls_districts.shp'
shapefile = gpd.read_file(shapefile_path)
feature = "thckess_m"

width = int((xmax - xmin) / new_resolution)
height = int((ymax - ymin) / new_resolution)

transform = rasterio.transform.from_bounds(xmin, ymin, xmax, ymax, width, height)


shapes = ((geom, value) for geom, value in zip(shapefile.geometry, shapefile[feature]))
hst = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, all_touched=True, dtype=rasterio.float32)
hst[hst == 0] = np.nan

T = k*hst

# Step 3 : save the raster as tif ---------------------------------------------
with rasterio.open(
    final_raster, 'w', driver='GTiff', height=height, width=width,
    count=1, dtype=rasterio.float32, crs=shapefile.crs, transform=transform
) as dst:
    dst.write(T, 1)


# Step 4: saving as an array --------------------------------------------------
with rasterio.open(final_raster) as Transmissivity:
    Transmissivity_arr = Transmissivity.read(1)
    
np.savetxt(final_array, Transmissivity_arr)

# Step 5: Visualization -------------------------------------------------------    
#keep only India
contour = np.loadtxt(f"{pathway}/Input_data/IGB/Array_data/Hbs.txt", dtype=np.float32)
contour[~np.isnan(contour)] = 1 
T = T*contour

unique = np.unique(T)
for i in range(len(unique)):
    T[T == unique[i]] = i
    
import cartopy.crs as ccrs
import cartopy.feature as cfeature

fz = 15 #font size
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(7, 4.3), subplot_kw={'projection': ccrs.PlateCarree()})

# Add OpenStreetMap layout

ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='gray',edgecolor='black',linewidth = 1,alpha=0.2)
ax.add_feature(cfeature.OCEAN, facecolor='white',edgecolor='black',linewidth = 1)
ax.add_feature(cfeature.BORDERS, linestyle='-', edgecolor='black',linewidth = 1)

# Plot matrix
start = 0.1  # Start at 10% of the colormap
end = 0.9    # End at 100% of the colormap
cmap = cmocean.cm.ice_r
truncated_cmap = cmap(np.linspace(start, end, cmap.N))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('truncated_cmap', truncated_cmap) #create a truncated colorbar to prevent to extrem colors

im = ax.imshow(T, extent=[xmin, xmax, ymin, ymax], transform=ccrs.PlateCarree(), cmap=cmap, origin='upper')


# Define labels
ax.set_xticks([int(xmin), int(xmin+0.25*(xmax-xmin)), int(xmin+0.5*(xmax-xmin)), int(xmin+0.75*(xmax-xmin)), int(xmin+1*(xmax-xmin))])  # longitude
ax.set_yticks([int(ymin), int(ymin+0.25*(ymax-ymin)), int(ymin+0.5*(ymax-ymin)), int(ymin+0.75*(ymax-ymin)), int(ymin+1*(ymax-ymin))])  # latitude
ax.set_xticklabels([str(int(xmin)), str(int(xmin+0.25*(xmax-xmin))), str(int(xmin+0.5*(xmax-xmin))), str(int(xmin+0.75*(xmax-xmin))), str(int(xmin+1*(xmax-xmin)))],fontsize = fz)  # Labels for longitudes
ax.set_yticklabels([str(int(ymin)), str(int(ymin+0.25*(ymax-ymin))), str(int(ymin+0.5*(ymax-ymin))), str(int(ymin+0.75*(ymax-ymin))), str(int(ymin+1*(ymax-ymin)))],fontsize = fz)  # Labels for latitudes

ax.set_xlabel("Longitude (°)",fontsize = fz)
ax.set_ylabel("Latitude (°)",fontsize = fz)

plt.savefig(final_figure)
plt.show()