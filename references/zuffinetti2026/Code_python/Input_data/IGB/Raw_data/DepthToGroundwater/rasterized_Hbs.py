import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling
from pyproj import Transformer
import matplotlib.pyplot as plt
import cmocean
pathway = "/homelocal/calculs/zuffinetti_gui/Code_python" #pathway to 'Code_python' folder


# Initialization --------------------------------------------------------------

original_file = f'{pathway}/Input_data/IGB/Raw_data/DepthToGroundwater/DTW_CGWB.tif'#original file in TIFF
final_raster = f'{pathway}/Input_data/IGB/Rasterized_data/Hbs.tif' # Choose where and how you want to save the final raster file as a .tif file with your new extent and new resolution
final_array = f'{pathway}/Input_data/IGB/Array_data/Hbs.txt' # Choose where and how you want to save the final array file as a .txt file with your new extent and new resolution
final_figure = f"{pathway}/Input_data/IGB/Figure/Hbs_IGB.png" # Choose where and how you want to save the final figure file as a .png file

xmin = 72.05 #New spatial extent, longitude min in degree
ymin = 21.05 #New spatial extent, latitude min in degree
xmax = 96.95 #New spatial extent, longitude max in degree
ymax = 33.95 #New spatial extent, latitude max in degree
resolution = 0.1  #New resolution, in degree

# Step 1 : Open original tiff file --------------------------------------------
with rasterio.open(original_file) as src:
    src_crs = src.crs  # CRS source (EPSG:3857)
    src_bounds = src.bounds  # raster bounds

# Step 2 : Defining the new extent in EPSG:3857 -------------------------------
    transformer = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
    xmin_proj, ymin_proj = transformer.transform(xmin, ymin)
    xmax_proj, ymax_proj = transformer.transform(xmax, ymax)

    bbox_proj = [{
        "type": "Polygon",
        "coordinates": [[
            [xmin_proj, ymin_proj], [xmin_proj, ymax_proj], [xmax_proj, ymax_proj], [xmax_proj, ymin_proj], [xmin_proj, ymin_proj]
        ]]
    }]


# Step 3 : Clip the raster to the new extent ----------------------------------
    out_image, out_transform = mask(src, bbox_proj, crop=True)
    out_meta = src.meta.copy()

# Step 4 : Defining the new extent in EPSG: 4326 ------------------------------
new_width = int((xmax - xmin) / resolution)
new_height = int((ymax - ymin) / resolution)
new_transform = from_bounds(xmin, ymin, xmax, ymax, new_width, new_height)

# Step 5 : Reproject and change resolution ------------------------------------
new_data = np.empty((out_image.shape[0], new_height, new_width), dtype=out_image.dtype)


for i in range(out_image.shape[0]):  # for each band RGB
    reproject(
        source=out_image[i],
        destination=new_data[i],
        src_transform=out_transform,
        src_crs=src_crs,
        dst_transform=new_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.nearest
    )

# Step 6 ; Convert in gray scale and keep only the 6 values corresponding to the 6 DTW
gray_data = (0.2989 * new_data[0] + 0.5870 * new_data[1] + 0.1140 * new_data[2]).astype(new_data.dtype)


valid_values = [68, 34, 138, 69, 221,51]
gray_data = np.where(np.isin(gray_data, valid_values), gray_data, 0)
gray_data = np.array(gray_data,dtype = np.float64)

# Step 7 : Update of metadata for only one band (as we are now working with gray-scale
out_meta.update({
    "driver": "GTiff",
    "height": new_height,
    "width": new_width,
    "count": 1,  # One band only
    "transform": new_transform,
    "crs": "EPSG:4326",
    "dtype": str(gray_data.dtype)
})


# Step 8 : Open the Specific yield for having the contour of the IGB ----------
def get_Indian_IGB_contour():
    
    import geopandas as gpd
    from rasterio.features import rasterize
    # Step 1 : Open shapefile -----------------------------------------------------
    shapefile = gpd.read_file(f'{pathway}/Input_data/IGB/Raw_data/Aquifer_thickness/Data_from_Solar_project/combined_SY_wls_districts.shp')

    # Step 2 : convert to raster the appropriate feature --------------------------
    feature = "Sy_mean"

    width = int((xmax - xmin) / resolution)
    height = int((ymax - ymin) / resolution)

    transform = rasterio.transform.from_bounds(xmin, ymin, xmax, ymax, width, height)

    shapes = ((geom, value) for geom, value in zip(shapefile.geometry, shapefile[feature]))
    contour_IGB = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, all_touched=True, dtype=rasterio.float32)
    contour_IGB[contour_IGB == 0] = np.nan
    contour_IGB[contour_IGB>=0] = 1
    return contour_IGB
contour_IGB = get_Indian_IGB_contour()

# Step 9 : Remove artefacts ---------------------------------------------------    
Hbs_arr = gray_data*contour_IGB
Hbs_arr[Hbs_arr == 0] = np.nan
Hbs_arr[85:,170:] =np.nan # remove artefacts
Hbs_arr[:16,:] =np.nan # remove artefacts



# Step 10 : Give to each gray scale its corresponding DTW value ---------------
Hbs_arr[Hbs_arr == 68] = 30
Hbs_arr[Hbs_arr == 34] = 50
Hbs_arr[Hbs_arr == 138] = 15
Hbs_arr[Hbs_arr == 69] = 3.5
Hbs_arr[Hbs_arr == 221] = 7.5
Hbs_arr[Hbs_arr == 51] = 1

# Step 11 : Save the final result as TIFF and .txt ----------------------------
with rasterio.open(final_raster, "w", **out_meta) as dest:
    dest.write(Hbs_arr, 1)  # Écrire la bande unique en niveaux de gris

np.savetxt(final_array, Hbs_arr)


# Step 12 : Plot --------------------------------------------------------------

unique = np.unique(Hbs_arr)
for i in range(len(unique)):
    Hbs_arr[Hbs_arr == unique[i]] = i
    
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
end = 1    # End at 100% of the colormap
cmap = cmocean.cm.ice_r
truncated_cmap = cmap(np.linspace(start, end, cmap.N))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('truncated_cmap', truncated_cmap) #create a truncated colorbar to prevent to extrem colors

im = ax.imshow(Hbs_arr, extent=[xmin, xmax, ymin, ymax], transform=ccrs.PlateCarree(), cmap=cmap, origin='upper')


# Define labels
ax.set_xticks([int(xmin), int(xmin+0.25*(xmax-xmin)), int(xmin+0.5*(xmax-xmin)), int(xmin+0.75*(xmax-xmin)), int(xmin+1*(xmax-xmin))])  # longitude
ax.set_yticks([int(ymin), int(ymin+0.25*(ymax-ymin)), int(ymin+0.5*(ymax-ymin)), int(ymin+0.75*(ymax-ymin)), int(ymin+1*(ymax-ymin))])  # latitude
ax.set_xticklabels([str(int(xmin)), str(int(xmin+0.25*(xmax-xmin))), str(int(xmin+0.5*(xmax-xmin))), str(int(xmin+0.75*(xmax-xmin))), str(int(xmin+1*(xmax-xmin)))],fontsize = fz)  # Labels for longitudes
ax.set_yticklabels([str(int(ymin)), str(int(ymin+0.25*(ymax-ymin))), str(int(ymin+0.5*(ymax-ymin))), str(int(ymin+0.75*(ymax-ymin))), str(int(ymin+1*(ymax-ymin)))],fontsize = fz)  # Labels for latitudes

ax.set_xlabel("Longitude (°)",fontsize = fz)
ax.set_ylabel("Latitude (°)",fontsize = fz)

plt.savefig(final_figure)
plt.show()