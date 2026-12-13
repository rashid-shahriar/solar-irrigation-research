import numpy as np
import pandas as pd
import xarray as xr
import time
import cmocean
import rasterio
from rasterio.transform import from_origin, from_bounds
import matplotlib.pyplot as plt  # for visualization
import matplotlib.cm as cm

pathway = "/homelocal/calculs/zuffinetti_gui/Code_python" #pathway to 'Code_python' folder


# Inputs ----------------------------------------------------------------------


months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
final_raster = f'{pathway}/Input_data/IGB/Rasterized_data/temperature_mean.tif' # Choose where and how you want to save the final raster file as a .tif file with your new extent and new resolution    
final_array = f'{pathway}/Input_data/IGB/Array_data/Temp.txt' # Choose where and how you want to save the final array file as a .txt file with your new extent and new resolution
final_figure = f"{pathway}/Input_data/IGB/Figure/Temperature_annual_mean_IGB.png" # Choose where and how you want to save the final figure file as a .png file
lon_min = 72.05 #New spatial extent, longitude min in degree
lat_min = 21.05 #New spatial extent, latitude min in degree
lon_max = 96.95 #New spatial extent, longitude max in degree
lat_max = 33.95 #New spatial extent, latitude max in degree
resolution = 0.1  #New resolution, in degree
start = time.time()



# Step 1: Open temperature files -----------------------------------------------
monthly_array = []
for month in months:
    Temperature_path = f'{pathway}/Input_data/IGB/Raw_data/temperature/ERA5_IGB_2m_temp_{month}.nc'
    ds    = xr.open_dataset(Temperature_path)
    var   = "t2m" 
    temp = ds[var]
    temp_temporary = np.array(temp).transpose(1,2,0)-273.15 #set to right format + convert Kelvin to Celcius
    monthly_array.append(temp_temporary)
    
temps = np.concatenate(monthly_array,axis=2)

contour = np.loadtxt(f"{pathway}/Input_data/IGB/Array_data/Hbs.txt", dtype=np.float32)
contour[~np.isnan(contour)] = 1 
temps = temps[:-1,:-1,:]*contour[:,:,None]


# Step 2: Save Temp as an array  ----------------------------------------------
with open(final_array, 'w') as f:
    f.write(f"{temps.shape}\n")
    np.savetxt(f, temps.reshape(-1, temps.shape[-1]))

# Step 3: Save Temp annual mean as a tif file  ---------------------------------
temperature = np.mean(temps,2)

# Calculer les paramètres de transformation
transform = from_origin(lon_min, lat_max, resolution, resolution)

# Définir les métadonnées du raster
metadata = {
    'driver': 'GTiff',
    'height': temperature.shape[0],
    'width': temperature.shape[1],
    'count': 1,
    'dtype': temperature.dtype,
    'crs': 'EPSG:4326',  # Système de coordonnées, ici WGS84
    'transform': transform
}

with rasterio.open(final_raster, 'w', **metadata) as dst:
    dst.write(temperature, 1)
    
# Step 3.bis: Adjust the georeferencing to remove the offset ---------------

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

new_extent = (lon_min, lat_min, lon_max, lat_max)  # Shift latitude down
modify_raster_georef_only(final_raster, final_raster, new_extent)
    

# Step 4: Visualization ------------------------------------------------------- 



import cartopy.crs as ccrs
import cartopy.feature as cfeature

fz =15 #font size
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(8, 7), subplot_kw={'projection': ccrs.PlateCarree()})

# Add OpenStreetMap layout

ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='gray',edgecolor='black',linewidth = 1,alpha=0.2)
ax.add_feature(cfeature.OCEAN, facecolor='white',edgecolor='black',linewidth = 1)
ax.add_feature(cfeature.BORDERS, linestyle='-', edgecolor='black',linewidth = 1)

# Plot matrix
start = 0  # Start at 10% of the colormap
end = 1    # End at 100% of the colormap
cmap = cmocean.cm.solar
truncated_cmap = cmap(np.linspace(start, end, cmap.N))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('truncated_cmap', truncated_cmap) #create a truncated colorbar to prevent to extrem colors

# Create a log colorbar
 
sm = cm.ScalarMappable(cmap=cmap)
sm.set_array(temperature)
sm.set_clim(vmin=10, vmax=35) 
cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.05, pad=0.04)
cbar.set_label("(-)",loc="center",fontsize = fz)

# Plot matrix
im = ax.imshow(temperature, extent=[lon_min, lon_max, lat_min, lat_max], transform=ccrs.PlateCarree(),vmin = 10, vmax = 35, cmap=cmap, origin='upper')



# Define labels
ax.set_xticks([int(lon_min), int(lon_min+0.25*(lon_max-lon_min)), int(lon_min+0.5*(lon_max-lon_min)), int(lon_min+0.75*(lon_max-lon_min)), int(lon_min+1*(lon_max-lon_min))])  # longitude
ax.set_yticks([int(lat_min), int(lat_min+0.25*(lat_max-lat_min)), int(lat_min+0.5*(lat_max-lat_min)), int(lat_min+0.75*(lat_max-lat_min)), int(lat_min+1*(lat_max-lat_min))])  # latitude
ax.set_xticklabels([str(int(lon_min)), str(int(lon_min+0.25*(lon_max-lon_min))), str(int(lon_min+0.5*(lon_max-lon_min))), str(int(lon_min+0.75*(lon_max-lon_min))), str(int(lon_min+1*(lon_max-lon_min)))],fontsize = fz)  # Labels for longitudes
ax.set_yticklabels([str(int(lat_min)), str(int(lat_min+0.25*(lat_max-lat_min))), str(int(lat_min+0.5*(lat_max-lat_min))), str(int(lat_min+0.75*(lat_max-lat_min))), str(int(lat_min+1*(lat_max-lat_min)))],fontsize = fz)  # Labels for latitudes

ax.set_xlabel("Longitude (°)",fontsize = fz)
ax.set_ylabel("Latitude (°)",fontsize = fz)
plt.savefig(final_figure)
plt.show()

