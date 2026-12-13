# -*- coding: utf-8 -*-
"""
Created on Fri Jan 10 10:51:53 2025

@author: guillaume
"""

import pandas as pd
import pvlib
import matplotlib.pyplot as plt  # for visualization
import numpy as np
import time
import cmocean
import rasterio
from rasterio.transform import from_origin, from_bounds
import matplotlib.cm as cm
import xarray as xr        
from tqdm import tqdm                              

pathway = "/homelocal/calculs/zuffinetti_gui/Code_python" #pathway to 'Code_python' folder


# Inputs ----------------------------------------------------------------------
SSRD_path = f'{pathway}/Input_data/IGB/Raw_data/Irradiance/ERA5_IGB_ssrd.nc'  # Replace with your HDF5 file path

months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
final_raster = f'{pathway}/Input_data/IGB/Rasterized_data/Gpv_annual_mean.tif' # Choose where and how you want to save the final raster file as a .tif file with your new extent and new resolution    
final_array = f'{pathway}/Input_data/IGB/Array_data/Gpv.txt' # Choose where and how you want to save the final array file as a .txt file with your new extent and new resolution
final_figure = f"{pathway}/Input_data/IGB/Figure/Gpv_IGB.png" # Choose where and how you want to save the final figure file as a .png file
lon_min = 72.05 #New spatial extent, longitude min in degree
lat_min = 21.05 #New spatial extent, latitude min in degree
lon_max = 96.95 #New spatial extent, longitude max in degree
lat_max = 33.95 #New spatial extent, latitude max in degree
resolution = 0.1  #New resolution, in degree
start = time.time()
start = time.time()

# Step 1: Calculate Gpv  ------------------------------------------------------
monthly_array = []
for month in months:
    SSRD_path = f'{pathway}/Input_data/IGB/Raw_data/Irradiance/ERA5_IGB_ssrd_{month}.nc'
    ds    = xr.open_dataset(SSRD_path)
    var   = "ssrd" 
    series = ds[var]
    accum = np.array(ds[var])
    GHI = np.empty_like(accum)
    GHI[0,:,:] = 0
    GHI[1:,:,:] = (accum[1:,:,:] - accum[:-1,:,:])/3600

    GHI[GHI<0] = 0
    GHI_temporary = np.array(GHI).transpose(1,2,0) #set to right format
    monthly_array.append(GHI_temporary)
    
ssrdc = np.concatenate(monthly_array,axis=2)

contour = np.loadtxt(f"{pathway}/Input_data/IGB/Array_data/Hbs.txt", dtype=np.float32)


                               
lats, lons = series.latitude.values[:-1], series.longitude.values[:-1]
times = pd.date_range(start="2024-01-01 00:00", end="2024-12-31 23:00", freq="H")    
lon_m, lat_m = np.meshgrid(lons, lats)

Gpv   = np.empty((lat_m.shape[0],lat_m.shape[1],times.shape[0]))    

for i, lat in enumerate(tqdm(lats, desc=f"lat", leave=False)):
    for j, lon in enumerate(lons):
        if np.isnan(contour[i,j]):
            Gpv[i,j,:] = np.nan
        else:
            ghi = pd.DataFrame({"valid_time": times, "ssrd": ssrdc[i, j,:]})
            ghi.set_index("valid_time", inplace=True)
            ghi = ghi["ssrd"]
            if ghi.isnull().all():
                continue
            
            #optimal tilt and azimuth
            if lat>0:
                    surf_tilt = 1.3793+ (1.2011+ (-0.014404 +0.000080509*lat)*lat)*lat;
                    surf_azimuth = 180
            elif lat<0:
                surf_tilt =-(-0.41657+ (1.4216+ (0.024051+0.00021828*lat)*lat)*lat); 
                surf_azimuth = 0
            if (surf_tilt<10) and (surf_tilt>=0):
                surf_tilt=10;           
     
     
            solpos  = pvlib.solarposition.get_solarposition(times, lat, lon)
            zenith  = solpos["apparent_zenith"]
            azimuth = solpos["azimuth"]
     
     
            dni = pvlib.irradiance.disc(
                   ghi, zenith, ghi.index.dayofyear)["dni"]
            dni = np.clip(dni, a_min=0, a_max=None)    
     
            dhi = ghi - dni * np.cos(np.radians(zenith))
     
         
            poa = pvlib.irradiance.get_total_irradiance(
                    surface_tilt    = surf_tilt,
                    surface_azimuth = surf_azimuth,
                    solar_zenith    = zenith,
                    solar_azimuth   = azimuth,
                    dni = dni, ghi = ghi, dhi = dhi,
                    albedo = 0.2,
                    model  = "isotropic"
                  )
     
            Gpv[i,j,:] = (poa["poa_global"].values)

 

print(time.time() - start)

# Step 2: Save Gpv as an array  ----------------------------------------------
with open(final_array, 'w') as f:
    f.write(f"{Gpv.shape}\n")
    np.savetxt(f, Gpv.reshape(-1, Gpv.shape[-1]))

# Step 3: Save Gpv annual mean as a tif file  ---------------------------------
Gpv_arr = np.mean(Gpv,2)
# Calculer les paramètres de transformation
transform = from_origin(lon_min, lat_max, resolution, resolution)

# Définir les métadonnées du raster
metadata = {
    'driver': 'GTiff',
    'height': Gpv_arr.shape[0],
    'width': Gpv_arr.shape[1],
    'count': 1,
    'dtype': Gpv_arr.dtype,
    'crs': 'EPSG:4326',  # Système de coordonnées, ici WGS84
    'transform': transform
}

with rasterio.open(final_raster, 'w', **metadata) as dst:
    dst.write(Gpv_arr, 1)
    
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
contour = np.loadtxt(f"{pathway}/Input_data/IGB/Array_data/Hbs.txt", dtype=np.float32)
contour[~np.isnan(contour)] = 1 
Gpv_arr = Gpv_arr*contour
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
sm.set_array(Gpv_arr)
sm.set_clim(vmin=150, vmax=300) 
cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.05, pad=0.04)
cbar.set_label("(-)",loc="center",fontsize = fz)

# Plot matrix
im = ax.imshow(Gpv_arr, extent=[lon_min, lon_max, lat_min, lat_max], transform=ccrs.PlateCarree(),vmin = 150, vmax = 300, cmap=cmap, origin='upper')



# Define labels
ax.set_xticks([int(lon_min), int(lon_min+0.25*(lon_max-lon_min)), int(lon_min+0.5*(lon_max-lon_min)), int(lon_min+0.75*(lon_max-lon_min)), int(lon_min+1*(lon_max-lon_min))])  # longitude
ax.set_yticks([int(lat_min), int(lat_min+0.25*(lat_max-lat_min)), int(lat_min+0.5*(lat_max-lat_min)), int(lat_min+0.75*(lat_max-lat_min)), int(lat_min+1*(lat_max-lat_min))])  # latitude
ax.set_xticklabels([str(int(lon_min)), str(int(lon_min+0.25*(lon_max-lon_min))), str(int(lon_min+0.5*(lon_max-lon_min))), str(int(lon_min+0.75*(lon_max-lon_min))), str(int(lon_min+1*(lon_max-lon_min)))],fontsize = fz)  # Labels for longitudes
ax.set_yticklabels([str(int(lat_min)), str(int(lat_min+0.25*(lat_max-lat_min))), str(int(lat_min+0.5*(lat_max-lat_min))), str(int(lat_min+0.75*(lat_max-lat_min))), str(int(lat_min+1*(lat_max-lat_min)))],fontsize = fz)  # Labels for latitudes

ax.set_xlabel("Longitude (°)",fontsize = fz)
ax.set_ylabel("Latitude (°)",fontsize = fz)
plt.savefig(final_figure)
plt.show()

