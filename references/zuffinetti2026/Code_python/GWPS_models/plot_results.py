import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from coordinate2pixel import coordinate2pixel
import datetime
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import cmocean
fz = 15 #font size for the plot; unit: nb of pixel; format: integer
def plot_map_annual_mean(Region, saved_figure_path,maps,cmap,vmin,vmax, save,colorbar):
# Plot the map with a google maps background of the specified region

#Input ------------------------------------------------------------------------
    # Region = Geographical zone of the whole input data maps; format: string;
    # saved_figure_path : path to the saving folder for the plot; format: string
    # maps : result you want to plot; format: 2D numpy array
    # cmap: colorbar style
    # vmin : minimum value for the colorbar; format: float
    # vmax : maximum value for the colorbar; format: float
    # colorbar : binary value to say if you want to show the colorbar or not; format: True or False
# -----------------------------------------------------------------------------
    
    start = 0.1  # Start at 10% of the colormap
    end = 1    # End at 100% of the colormap
    truncated_cmap = cmap(np.linspace(start, end, cmap.N))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list('truncated_cmap', truncated_cmap) #create a truncated colorbar to prevent to extrem colors
    
    # Définir la valeur spécifique à colorier et sa couleur
    target_value = -1  #
    special_color = (0.45, 0.45, 0.45)  # Gris en RGB
    
    # Modifier la colormap de base
    num_colors = 256
    cmap_base = plt.get_cmap(cmap)
    new_colors = cmap_base(np.linspace(0, 1, num_colors))
    new_cmap = mcolors.ListedColormap(new_colors)
    
    # Création du masque pour les valeurs -1
    special_mask = maps < 0
    
    if "IGB" in Region:
        xmin = 72.05 #New spatial extent, longitude min in degree
        ymin = 21.05 #New spatial extent, latitude min in degree
        xmax = 96.95 #New spatial extent, longitude max in degree
        ymax = 33.95 #New spatial extent, latitude max in degree
        new_resolution = 0.1  #New resolution, in degree
    
    elif"Africa" in Region:
        xmin = -20.1 #New spatial extent, longitude min in degree
        ymin = -37.9 #New spatial extent, latitude min in degree
        xmax = 53.9 #New spatial extent, longitude max in degree
        ymax = 39.9 #New spatial extent, latitude max in degree
        new_resolution = 0.25  #New resolution, in degree
        
    


    plt.rcParams['font.family'] = 'sans-serif'
    if "IGB" in Region:
        fig, ax = plt.subplots(figsize=(7, 4.3), subplot_kw={'projection': ccrs.PlateCarree()})
    elif "Africa" in Region:
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={'projection': ccrs.PlateCarree()})
        

    # Add OpenStreetMap layout

    ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='gray',edgecolor='black',linewidth = 1,alpha=0.2)
    ax.add_feature(cfeature.OCEAN, facecolor='white',edgecolor='black',linewidth = 1)
    ax.add_feature(cfeature.BORDERS, linestyle='-', edgecolor='black',linewidth = 1)
    
    # Create a colorbar
    if colorbar:
        sm = cm.ScalarMappable(cmap=new_cmap)
        sm.set_array(maps)
        sm.set_clim(vmin=vmin, vmax=vmax) 
        if "IGB" in Region:
            cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.0245, pad=0.04)
        elif "Africa" in Region:
            cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.05, pad=0.04)
        cbar.set_label("(-)",loc="center",fontsize = fz)
    
    # Plot matrix
    im = ax.imshow(np.ma.masked_where(special_mask, maps), extent=[xmin, xmax, ymin, ymax], transform=ccrs.PlateCarree(),vmin = vmin, vmax = vmax, cmap=new_cmap, origin='lower')
    # Superposition de la couleur spéciale sur les -1
    ax.imshow(
    special_mask,
    extent=[xmin, xmax, ymin, ymax],
    transform=ccrs.PlateCarree(),
    cmap=mcolors.ListedColormap([special_color]),
    origin='lower',
    alpha=special_mask.astype(float)  # Rendre transparent les pixels normaux
)

    # Define labels
    ax.set_xticks([int(xmin), int(xmin+0.25*(xmax-xmin)), int(xmin+0.5*(xmax-xmin)), int(xmin+0.75*(xmax-xmin)), int(xmin+1*(xmax-xmin))])  # longitude
    ax.set_yticks([int(ymin), int(ymin+0.25*(ymax-ymin)), int(ymin+0.5*(ymax-ymin)), int(ymin+0.75*(ymax-ymin)), int(ymin+1*(ymax-ymin))])  # latitude
    ax.set_xticklabels([str(int(xmin)), str(int(xmin+0.25*(xmax-xmin))), str(int(xmin+0.5*(xmax-xmin))), str(int(xmin+0.75*(xmax-xmin))), str(int(xmin+1*(xmax-xmin)))],fontsize = fz)  # Labels for longitudes
    ax.set_yticklabels([str(int(ymin)), str(int(ymin+0.25*(ymax-ymin))), str(int(ymin+0.5*(ymax-ymin))), str(int(ymin+0.75*(ymax-ymin))), str(int(ymin+1*(ymax-ymin)))],fontsize = fz)  # Labels for latitudes

    ax.set_xlabel("Longitude (°)",fontsize = fz)
    ax.set_ylabel("Latitude (°)",fontsize = fz)
    if save == "yes":
        plt.savefig(saved_figure_path)
    plt.show()
    
    
# -----------------------------------------------------------------------------
def plot_results_for_studied_area(Region, saved_figure_path,Study_location, Q_test, Q_eval, save):
#Plot the flow rate time-series for one pixel. On the same graph is plotted: the time-series given by the physics-based model, the time-series estimated by the Random Forest Regressor and the interval of confiance of the Random Forest Regressor

# Input -----------------------------------------------------------------------
    # studied_pixel: pixel we want to see; must be an integer between 0 and Q_eval.shape[0]; format: integer
    #Q_test: flow rate time series corresponding to the testing dataset; unit: m3/day; format:3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)
    #Q_eval: dictionnary containing the flow rate time-series corresponding to the power law coefficient parameters predicted by the Random Forest Regressor and the interval of confiance of the prediction; unit: m3/day; format: dictionnary of 3 3D numpy array in shape ((1-train_ratio*Number of pixel studied)*number of time_step*1)

#Output -----------------------------------------------------------------------
    #plot of: the time-series given by the physics-based model, the time-series estimated by the emulator and the interval of confiance of the emulator 
# -----------------------------------------------------------------------------    
        
    Study_area = np.array([Study_location,Study_location])    
    I,J = coordinate2pixel(Region,Study_area)#Considered lines and columns in the input data matrixes of the study area; format = I ==> np.array of shape I.shape[0], J ==> format = np.array of shape J.shape[0]
    print(I,J)
    
    if Region == 'IGB':
        # time zone of +5h30 compared to UTC
        Q_t = np.concatenate(([0,0,0,0,0],Q_test[I,J,:].flatten()),axis=0)
        Q_m = np.concatenate(([0,0,0,0,0],np.array(Q_eval['median'])[I,J,:].flatten()),axis=0)
        Q_ub =np.concatenate(([0,0,0,0,0],np.array(Q_eval['upper bound'])[I,J,:].flatten()),axis=0)
        Q_lb = np.concatenate(([0,0,0,0,0],np.array(Q_eval['lower bound'])[I,J,:].flatten()),axis=0)
    elif Region == "Africa":
        # time zone of +2h compared to UTC
        Q_t = np.concatenate(([0,0],Q_test[I,J,:].flatten()),axis=0)
        Q_m = np.concatenate(([0,0],np.array(Q_eval['median'])[I,J,:].flatten()),axis=0)
        Q_ub =np.concatenate(([0,0],np.array(Q_eval['upper bound'])[I,J,:].flatten()),axis=0)
        Q_lb = np.concatenate(([0,0],np.array(Q_eval['lower bound'])[I,J,:].flatten()),axis=0)

    


    dates = [datetime.datetime(2024, 1, 1) + datetime.timedelta(hours=i) for i in range(24*366)]

    plt.rcParams['font.family'] = 'sans-serif'
    
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(dates[24*0:24*1], Q_t[24*0:24*1], label='Physics-based solution')
    ax.plot(dates[24*0:24*1],Q_m[24*0:24*1], label='Emulator solution', linestyle='--')
    ax.plot(dates[24*0:24*1],Q_lb[24*0:24*1], color ='grey', linestyle='-')
    ax.plot(dates[24*0:24*1],Q_ub[24*0:24*1],color = 'grey', linestyle='-')
    ax.fill_between(dates[24*0:24*1], Q_lb[24*0:24*1], Q_ub[24*0:24*1], color='lightgrey', alpha=0.5)

    
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    

    ticks = [datetime.datetime(2024, 1, 1, hour=h) for h in range(0, 24, 6)]
    ticks.append(datetime.datetime(2024, 1, 2, hour=0))
    ax.set_xticks(ticks)
    
    # Labels et titre
    jour = dates[24*0].strftime("%d %B")
    
    plt.xticks(fontsize = fz)
    plt.yticks(fontsize = fz)
    plt.xlabel(jour, fontsize = fz)
    plt.ylabel("Abstractable groundwater volume (m$^{3}$/hour)", fontsize = fz)
    plt.legend(fontsize = fz)
    plt.grid(True)
    plt.tight_layout()
    if save == "yes":
        plt.savefig(saved_figure_path)

    plt.show()
    
    print('The physics-based solution lies outside the confidence interval ' +str(100*np.sum((Q_t<Q_lb)|(Q_t>Q_ub))/Q_test.shape[-1])+'% of the time throughout the year')


    