print("=" * 50, flush=True)
print("COMPUTATIONS_GRAPHS.PY IS LOADING", flush=True)
print("=" * 50, flush=True)

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
import scipy 
import matplotlib as mpl
from matplotlib import gridspec
import matplotlib.patches as patches
import io, base64


import time
from functools import wraps

from loadwclasses import NDStandardScaler, PhysModel

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)



class InputComputations:
    def __init__(self):
        pass
     
    
    def contour_plot(self, plot_type='T', tstind=730, clr="plasma", 
                 data=None, meshplotx=None, meshploty=None, 
                 u1_result=None, u2_result=None):
           
        plot_unit = '(°C)' if (plot_type == 'T') else ('(db)' if plot_type == 'M' else "")
        
        colors = ['r', 'b', 'g']
        
        fig_attr = 'figcon' + plot_type
        ax_attr = 'axcon' + plot_type
        widget_attr = 'cont' + plot_type + '_widget'
        con_attr = 'con' + plot_type
        dispcon_attr = 'dispcon' + plot_type
        cbar_attr = 'cbar' + plot_type        
             
        # Get number of datasets
        num_datasets = len(data)
        
        # Calculate the aspect ratio of the mesh data to determine appropriate figure height
        # Use the first dataset to determine aspect ratio
        x_range = np.max(meshplotx[0]) - np.min(meshplotx[0])
        y_range = np.max(meshploty[0]) - np.min(meshploty[0])
        mesh_aspect_ratio = y_range / x_range if x_range > 0 else 1.0
        
        # Calculate figure height based on width and mesh aspect ratio
        # Account for 3 columns (2 plots + colorbar) and multiple datasets
        # Effective plot width per subplot (accounting for 2 plots + small colorbar)
        fig_width = 16
        effective_plot_width = fig_width / 2.3  # Approximate width per contour plot
        subplot_height = effective_plot_width * mesh_aspect_ratio
        
        # Add spacing for text labels and padding
        text_height = 0.5  # Height for dataset labels
        padding_per_row = 0.8  # Padding between rows
        fig_height = num_datasets * (subplot_height + text_height + padding_per_row)
        
        # Clear or create figure
        if hasattr(self, fig_attr) and getattr(self, fig_attr) is not None:
            getattr(self, fig_attr).clear()
        else:
            # Adjust figure height based on number of datasets
            #setattr(self, fig_attr, plt.figure(figsize=(16, 2 * num_datasets)))
            setattr(self, fig_attr, plt.figure())
        
        fig = getattr(self, fig_attr)
        
        # Create outer GridSpec: one row per dataset
        outer_gs = gridspec.GridSpec(num_datasets, 1, figure=fig, hspace=0.2)
        
        # Store axes for all rows
        ax_list = []
        con_list = []
        dispcon_list = []
        cbar_list = []
        
        # Determine number of columns based on whether we have displacement data
        num_cols = 3 #if has_displacement else 2  # plots + colorbar (with or without displacement)
        width_ratios = [1, 1, 0.05] #if has_displacement else [1, 0.05]

        
        # Loop through each dataset
        for valspind in range(num_datasets):
            # Create inner GridSpec for this row: text + plots + colorbar
            inner_gs = gridspec.GridSpecFromSubplotSpec(
                2, num_cols, 
                subplot_spec=outer_gs[valspind],
                width_ratios=width_ratios,
                height_ratios=[0.1, 1],
                wspace=0.3,
                hspace=0.35
            )
            
            # Add text label above the plots
            text_ax = fig.add_subplot(inner_gs[0, :])
            text_ax.text(0.5, 0.5, f"Dataset {valspind + 1}", 
                        ha='center', va='center', 
                        fontsize=12, fontweight='bold',color=colors[valspind])
            text_ax.axis('off')
            
            # Create axes for this row using the inner GridSpec
            #if has_displacement:
            ax_row = [fig.add_subplot(inner_gs[1, 0]), 
                      fig.add_subplot(inner_gs[1, 1])]
            cbar_ax = fig.add_subplot(inner_gs[1, 2])
           
            
            ax_list.append(ax_row)
            
            # Calculate color scale for this dataset
            vmin = np.min(data[valspind][tstind])
            vmax = np.max(data[valspind][tstind])
            
            
            
            # Check if data range is sufficient for contour levels
            if np.isclose(vmin, vmax, rtol=1e-9):
                # Data is uniform or nearly uniform - use a small range around the value
                center = vmin
                epsilon = max(abs(center) * 1e-6, 1e-10)  # Scale epsilon to data magnitude
                levels = np.linspace(center - epsilon, center + epsilon, 21)
                print(f"levels had to be flattened for the {plot_type} graph")
            else:
                levels = np.linspace(vmin, vmax, 21)
                print(f"levels for the {plot_type} graph were not flattened. current levels: ", levels)
            
            
            # Create contour plot without deformation
            con = ax_row[0].contourf(meshplotx[0] * 100, 
                                     meshploty[valspind] * 100, 
                                     data[valspind][tstind], 
                                     cmap=clr, levels=levels)
            con_list.append(con)
            # Create contour plot with deformation (if displacement data available)
            dispcon = ax_row[1].contourf(
                meshplotx[valspind] * 100 + u1_result[valspind][tstind] * 100,
                meshploty[valspind] * 100 + u2_result[valspind][tstind] * 100,
                data[valspind][tstind],
                cmap=clr, levels=levels)
            dispcon_list.append(dispcon)
            
            # Match axes limits
            xlim = ax_row[0].get_xlim()
            ylim = ax_row[0].get_ylim()
            ax_row[1].set_xlim(xlim)
            ax_row[1].set_ylim(ylim)
            
            
            
            # Set equal aspect ratio
            ax_row[0].set_aspect('equal')
            ax_row[1].set_aspect('equal')
            
            ax_row[0].set_title(f"{plot_type} {plot_unit} profile without deformation")
            ax_row[1].set_title(f"{plot_type} {plot_unit} profile with deformation")
            
            cbar = fig.colorbar(dispcon, cax=cbar_ax)
            
            cbar_list.append(cbar)
        
        # Store all axes and objects
        setattr(self, ax_attr, ax_list)
        setattr(self, con_attr, con_list)
        setattr(self, dispcon_attr, dispcon_list)
        setattr(self, cbar_attr, cbar_list)
        
        # Create or update canvas
        if not hasattr(self, widget_attr) or getattr(self, widget_attr) is None:
            setattr(self, widget_attr, FigureCanvasKivyAgg(fig))
            print(f"The invoked {plot_type} contour graph is now a property of its parent")
        else:
            getattr(self, widget_attr).draw()
            print(f"The {plot_type} contour graph has been updated")
        
        return getattr(self, widget_attr)     
        
        
    def make_rect(self, asp_ratio, axes, positions=['NW', 'NW'], size=0.2):  # this assumes that there are two plots side by side
        
        # positions is an array of the position of the rect for each axis. Takes NE, NW, SE, SW
        print(f"positions: {positions}")
        right_pos = axes[1].get_position()
        left_pos = axes[0].get_position()
        # bboxes = [left_pos, right_pos] 
        print("right offset: ", right_pos, " left offset: ", left_pos)
        rel_pos_center = np.empty([2,2])
        
        for dir in range(2): 
            offset_y = 0.1
            offset_x = 0.2
            
            y = offset_y if positions[dir][0] == 'S' else (1-offset_y if positions[dir][0] == 'N' else None) # the other case should be N but it will also default to the N case
            x = offset_x if positions[dir][1] == 'W' else (1-offset_x if positions[dir][1] == 'E' else None) # same situation w E and W 
            if y == None or x == None: 
                print("Positions not set. Exiting function") 
                continue  
         
            
            rel_pos_center[dir] = [x, y] 
            print(f"rel_pos_center for axis {dir}: {rel_pos_center}")
       
            print("aspect ratio ", asp_ratio)
            # rel_dims = np.array([size, asp_ratio*size])
            rel_dims = np.array([size/(asp_ratio**0.5), (asp_ratio**0.5)*size])
            # rel_xy0 = np.array(rel_pos_center) - 0.5*np.array(rel_dims)
            rel_xy0 = rel_pos_center[dir] - 0.5*rel_dims
            print("relative position to a singular graph: ", rel_xy0)
            
            
            rect = patches.Rectangle((rel_xy0[0], rel_xy0[1]), rel_dims[0], rel_dims[1], 
                              edgecolor='black', # linewidth=1,
                              fill=False, # alpha=0.4,
                              transform=axes[dir].transAxes)  # This is the key addition

            
            axes[dir].plot(rel_pos_center[dir][0], rel_pos_center[dir][1], 
                          marker='o', markersize=5, color='red',
                          transform=axes[dir].transAxes)
            
                                        
            axes[dir].add_patch(rect)
            print(f"rect and dot have been added to axis {dir}")
    


class PhysComputations(InputComputations):
    def __init__(self):
        pass
        
        
    def preload_files(self):
        self.predictor = PhysModel()
        

    def predict_T_cl(self, multi_data):
        
        self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
                       
        #self.inputraw_lstm = self.predictor.input_array(self.params, self.inputtime)
        self.inputraw_lstm = self.predictor.input_array_sets(multi_data, self.inputtime)
        
        print("\n\n\n inputraw_lstm shape: ", self.inputraw_lstm.shape)
        print("inputraw_lstm (first part): ", self.inputraw_lstm[:,0:20,:])
        
        Ztest_transcombmulthtil_padded_mmsc = self.predictor.enc_cl_T_prediction(self.inputraw_lstm)
           
        
        self.transmulthTtil_padded_dec = self.predictor.T_data(Ztest_transcombmulthtil_padded_mmsc, self.inputraw_lstm)    
        self.transmulthcltil_padded_dec = self.predictor.cl_data(Ztest_transcombmulthtil_padded_mmsc, self.inputraw_lstm)  

        self.num_sets = self.inputraw_lstm.shape[0]      
    
    def predict_u1_u2(self): 
        self.u1_result, self.u2_result = self.predictor.u_data(self.inputraw_lstm)  

            
    def midpoint_plots(self):

        
        # Create the plot
        self.mdptT = np.empty([self.inputraw_lstm.shape[0], 1221])
        self.mdptT = self.transmulthTtil_padded_dec[:,:,14, 0]
        print(self.mdptT)
        
        self.mdptcl = np.empty([self.inputraw_lstm.shape[0], 1221])
        self.mdptcl = self.transmulthcltil_padded_dec[:,:,14, 0]
        print(self.mdptcl)

        
        self.figpnt=plt.figure(figsize=(12,5))
        gs = gridspec.GridSpec(1, 2, figure=self.figpnt, 
                          wspace=0.4,  # Increased horizontal space between subplots
                          left=0.08,   # Left margin
                          right=0.96,  # Right margin
                          bottom=0.12, # Bottom margin
                          top=0.92)    # Top margin
    
        # Create axes from GridSpec
        self.axespnt = [self.figpnt.add_subplot(gs[0]), self.figpnt.add_subplot(gs[1])]
        
        colors = ['r', 'b', 'g']
        markers = ['^', 'o', 's']
        labels = ['Case 1', 'Case 2', 'Case 3']
        
        # Initialize lists to store all plot objects
        self.pntpltT = []
        self.pntpltcl = []
        
        for i in range(self.inputraw_lstm.shape[0]):
            # plot() returns a list, so we append the first element [0]
            pltT = self.axespnt[0].plot(self.inputtime/3600, self.mdptT[i]-273.15, 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            pltcl = self.axespnt[1].plot(self.inputtime/3600, self.mdptcl[i], 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            
            self.pntpltT.append(pltT[0])  # Append the Line2D object
            self.pntpltcl.append(pltcl[0])


        self.axespnt[0].set_xlabel(r'Time (hr)')
        self.axespnt[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        self.axespnt[0].set_title('Mid point temperature vs time')
        self.axespnt[1].set_xlabel(r'Time (hr)')
        self.axespnt[1].set_ylabel(r'Moisture concentration $\left(\frac{mol}{m^3}\right)$')
        self.axespnt[1].set_title('Mid point water concentration vs time')
        self.axespnt[0].legend()
        self.axespnt[1].legend()

        self.make_rect(0.5, self.axespnt, ['SE', 'no'], 0.2)
        
        return self.figpnt
  
    
    def avg_data(self): 
        self.meshplotx,self.meshploty=np.empty([self.inputraw_lstm.shape[0],30,60]),np.empty([self.inputraw_lstm.shape[0],30,60])
        print(f"self.meshplotx shape: {self.meshplotx.shape}")
        for mshind in range(self.inputraw_lstm.shape[0]):
            linsptrialy=np.linspace(0,self.inputraw_lstm[(mshind),0,3]/100,30)
            linsptrialx=np.linspace(0,self.inputraw_lstm[(mshind),0,4]/200,60)
            self.meshplotx[mshind],self.meshploty[mshind]=np.meshgrid(linsptrialx,linsptrialy)
        
        x_range = np.max(self.meshplotx[0]) - np.min(self.meshplotx[0])
        y_range = np.max(self.meshploty[0]) - np.min(self.meshploty[0])
        print(f"self.meshplotx: {self.meshplotx}")
        print(f"self.meshplotx: {self.meshplotx}")
        self.mesh_aspect_ratio = y_range / x_range if x_range > 0 else 1.0
        
        self.transmulthTtil_padded_avg,self.transmulthMtil_padded_avg=np.empty([self.inputraw_lstm.shape[0],1221]),np.empty([self.inputraw_lstm.shape[0],1221])
        
 
        for csind in range(self.inputraw_lstm.shape[0]):
            area=scipy.integrate.simpson(scipy.integrate.simpson(np.ones_like(self.meshplotx[csind]), self.meshploty[csind], axis=0), self.meshplotx[csind,0], axis=0)
            for tind in range(1221):
     
                self.transmulthTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(self.transmulthTtil_padded_dec[csind,tind], self.meshploty[csind], axis=0), self.meshplotx[csind,0], axis=0)/area
               
                self.transmulthMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(self.transmulthcltil_padded_dec[csind,tind]*0.018/(0.12*1596), self.meshploty[csind], axis=0), self.meshplotx[csind,0], axis=0)/area
               
            print(csind)    

    def avg_plots(self):

     
        self.figavplt=plt.figure(figsize=(12,5))
        gs = gridspec.GridSpec(1, 2, figure=self.figavplt, 
                          wspace=0.4,  # Increased horizontal space between subplots
                          left=0.08,   # Left margin
                          right=0.96,  # Right margin
                          bottom=0.12, # Bottom margin
                          top=0.92)    # Top margin
    
        # Create axes from GridSpec
        self.axesav = [self.figavplt.add_subplot(gs[0]), self.figavplt.add_subplot(gs[1])]
      
        # self.figavplt,self.axesav=plt.subplots(nrows=1,ncols=2,figsize=(12,5))
        
        colors = ['r', 'b', 'g']
        markers = ['^', 'o', 's']
        labels = ['Case 1', 'Case 2', 'Case 3']
        
        # Initialize lists to store all plot objects
        self.avpltT = []
        self.avpltcl = []
        
        for i in range(self.inputraw_lstm.shape[0]):
            # plot() returns a list, so we append the first element [0]
            pltT = self.axesav[0].plot(self.inputtime/3600, self.transmulthTtil_padded_avg[i], 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            pltcl = self.axesav[1].plot(self.inputtime/3600, self.transmulthMtil_padded_avg[i], 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            
            self.avpltT.append(pltT[0])  # Append the Line2D object
            self.avpltcl.append(pltcl[0])
        
        
        #self.avpltT=self.axesav[0].plot(self.inputtime,self.transmulthTtil_padded_avg,'b^',markersize=4)
        self.axesav[0].set_xlabel(r'Time(hr)')
        self.axesav[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        self.axesav[0].set_title('Average temperature vs time')
        #self.avpltcl=self.axesav[1].plot(self.inputtime,self.transmulthMtil_padded_avg,'b^',markersize=4)
        self.axesav[1].set_xlabel(r'Time(hr)')
        self.axesav[1].set_ylabel(r'Moisture content (db)')
        self.axesav[1].set_title('Moisture content(db) vs time')
        
        self.make_rect(0.5, self.axesav, ['SE', 'NE'], 0.2)
        
        return self.figavplt

    def phys_contour_plots(self, plot_type='T', tstind=730, clr="plasma"):
        
        
        # Scale data
        if plot_type == 'T':
            data = self.transmulthTtil_padded_dec
            data = data - 273.15
            offset = 0  # Convert K to C for temperature
            # def scale(data): 
                # return data -273.15
            
        elif plot_type == 'M':
            data = self.transmulthcltil_padded_dec  # or whatever your cl data is called
            data = data*0.018/(0.12*1596)
            offset = 0  # No conversion needed
            # def scale(data): 
                # return data*0.018/(0.12*1596)

        else:
            raise ValueError(f"Unknown plot_type: {plot_type}")
        
        meshplotx = self.meshplotx
        meshploty = self.meshploty
        u1_result = self.u1_result
        u2_result = self.u2_result
        
        return self.contour_plot(plot_type, tstind, clr, data, meshplotx, meshploty, u1_result, u2_result)

    # Then call it like:
    def T_contour_data(self, tstind):
        return self.phys_contour_plots('T',tstind, clr="plasma")

    def cl_contour_data(self, tstind):
        return self.phys_contour_plots('M',tstind, clr="viridis")
        
@app.route("/")
def index():
    return render_template("basic-gui.html")


@app.route("/compute", methods=["POST"])
def compute():
    try:
        payload = request.get_json()
        multi_data = payload["data"]  # [range][case], shape [5][3]

        # Convert to numpy array for PhysModel
        multi_data_np = np.array(multi_data, dtype=float)
        
        multi_data_np[0] += 273
        print("Received multi_data shape:", multi_data_np.shape)

        # phys.preload_files()
        phys.predict_T_cl(multi_data_np)

        fig = phys.midpoint_plots()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)

        return jsonify({
            "status": "ok",
            "plot": img_b64
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500
        
phys = PhysComputations()
phys.preload_files()
if __name__ == "__main__":
    app.run(debug=True)
    
