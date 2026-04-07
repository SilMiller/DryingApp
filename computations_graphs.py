print("=" * 50, flush=True)
print("COMPUTATIONS_GRAPHS.PY IS LOADING", flush=True)
print("=" * 50, flush=True)


import matplotlib as mpl
mpl.use('Agg')  # Must be set before any other matplotlib imports
import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
import scipy 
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
     
    def _build_contour_figure(self, plot_type='T', tstind=730, clr="plasma",
                               data=None, meshplotx=None, meshploty=None,
                               u1_result=None, u2_result=None):
        """Builds and returns the matplotlib Figure. Backend-agnostic."""
        
        plot_unit = '(°C)' if (plot_type == 'T') else ('(db)' if plot_type == 'M' else "")
        colors = ['r', 'b', 'g']

        fig_attr = 'figcon' + plot_type
        ax_attr = 'axcon' + plot_type
        con_attr = 'con' + plot_type
        dispcon_attr = 'dispcon' + plot_type
        cbar_attr = 'cbar' + plot_type

        num_datasets = len(data)
        x_range = np.max(meshplotx[0]) - np.min(meshplotx[0])
        y_range = np.max(meshploty[0]) - np.min(meshploty[0])
        mesh_aspect_ratio = y_range / x_range if x_range > 0 else 1.0

        fig_width = 16
        effective_plot_width = fig_width / 2.3
        subplot_height = effective_plot_width * mesh_aspect_ratio
        text_height = 0.5
        padding_per_row = 0.8
        fig_height = num_datasets * (subplot_height + text_height + padding_per_row)

        if hasattr(self, fig_attr) and getattr(self, fig_attr) is not None:
            getattr(self, fig_attr).clear()
        else:
            setattr(self, fig_attr, plt.figure())

        fig = getattr(self, fig_attr)

        outer_gs = gridspec.GridSpec(num_datasets, 1, figure=fig, hspace=0.2)
        ax_list, con_list, dispcon_list, cbar_list = [], [], [], []

        num_cols = 3
        width_ratios = [1, 1, 0.05]

        for valspind in range(num_datasets):
            inner_gs = gridspec.GridSpecFromSubplotSpec(
                2, num_cols,
                subplot_spec=outer_gs[valspind],
                width_ratios=width_ratios,
                height_ratios=[0.1, 1],
                wspace=0.3,
                hspace=0.35
            )

            text_ax = fig.add_subplot(inner_gs[0, :])
            text_ax.text(0.5, 0.5, f"Dataset {valspind + 1}",
                         ha='center', va='center',
                         fontsize=12, fontweight='bold', color=colors[valspind])
            text_ax.axis('off')

            ax_row = [fig.add_subplot(inner_gs[1, 0]),
                      fig.add_subplot(inner_gs[1, 1])]
            cbar_ax = fig.add_subplot(inner_gs[1, 2])
            ax_list.append(ax_row)

            vmin = np.min(data[valspind][tstind])
            vmax = np.max(data[valspind][tstind])

            if np.isclose(vmin, vmax, rtol=1e-9):
                center = vmin
                epsilon = max(abs(center) * 1e-6, 1e-10)
                levels = np.linspace(center - epsilon, center + epsilon, 21)
            else:
                levels = np.linspace(vmin, vmax, 21)

            con = ax_row[0].contourf(meshplotx[0] * 100,
                                      meshploty[valspind] * 100,
                                      data[valspind][tstind],
                                      cmap=clr, levels=levels)
            con_list.append(con)

            dispcon = ax_row[1].contourf(
                meshplotx[valspind] * 100 + u1_result[valspind][tstind] * 100,
                meshploty[valspind] * 100 + u2_result[valspind][tstind] * 100,
                data[valspind][tstind],
                cmap=clr, levels=levels)
            dispcon_list.append(dispcon)

            xlim = ax_row[0].get_xlim()
            ylim = ax_row[0].get_ylim()
            ax_row[1].set_xlim(xlim)
            ax_row[1].set_ylim(ylim)

            ax_row[0].set_aspect('equal')
            ax_row[1].set_aspect('equal')
            ax_row[0].set_title(f"{plot_type} {plot_unit} profile without deformation")
            ax_row[1].set_title(f"{plot_type} {plot_unit} profile with deformation")

            cbar = fig.colorbar(dispcon, cax=cbar_ax)
            cbar_list.append(cbar)

        setattr(self, ax_attr, ax_list)
        setattr(self, con_attr, con_list)
        setattr(self, dispcon_attr, dispcon_list)
        setattr(self, cbar_attr, cbar_list)

        return fig 
        
    def contour_plot(self, plot_type='T', tstind=730, clr="plasma",
                     data=None, meshplotx=None, meshploty=None,
                     u1_result=None, u2_result=None):

        fig = self._build_contour_figure(plot_type, tstind, clr,
                                         data, meshplotx, meshploty,
                                         u1_result, u2_result)

        widget_attr = 'cont' + plot_type + '_widget'

        if not hasattr(self, widget_attr) or getattr(self, widget_attr) is None:
            setattr(self, widget_attr, FigureCanvasKivyAgg(fig))
            print(f"The invoked {plot_type} contour graph is now a property of its parent")
        else:
            getattr(self, widget_attr).draw()
            print(f"The {plot_type} contour graph has been updated")

        return getattr(self, widget_attr)

    def contour_plot_svg(self, plot_type='T', tstind=730, clr="plasma",
                         data=None, meshplotx=None, meshploty=None,
                         u1_result=None, u2_result=None):
        """Returns the contour plot as an SVG string for web delivery."""
        import io
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend, safe for Flask/threads

        fig = self._build_contour_figure(plot_type, tstind, clr,
                                         data, meshplotx, meshploty,
                                         u1_result, u2_result)
        buf = io.StringIO()
        fig.savefig(buf, format='svg', bbox_inches='tight')
        plt.close(fig)
        # Clear the stored figure ref so Kivy doesn't reuse a closed fig
        setattr(self, 'figcon' + plot_type, None)
        buf.seek(0)
        return buf.getvalue()        
        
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

    def _make_dual_plot(self, fig_attr, axes_attr, plt_attrs, data_pairs, labels_xy, titles, make_rect_args):
        """
        Generic helper for creating a dual-subplot line plot.

        Parameters
        ----------
        fig_attr    : str   – instance attribute name to store the Figure (e.g. 'figpnt')
        axes_attr   : str   – instance attribute name to store the axes list (e.g. 'axespnt')
        plt_attrs   : list  – two str attribute names for the collected Line2D lists
        data_pairs  : list  – two callables (index -> y_data) for left and right subplots
        labels_xy   : list  – [(xlabel0, ylabel0), (xlabel1, ylabel1)]
        titles      : list  – [title0, title1]
        make_rect_args: tuple – positional args forwarded to self.make_rect (after axes)
        """
        fig = plt.figure(figsize=(12, 5))
        gs = gridspec.GridSpec(
            1, 2, figure=fig,
            wspace=0.4, left=0.08, right=0.96, bottom=0.12, top=0.92
        )
        axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]

        setattr(self, fig_attr, fig)
        setattr(self, axes_attr, axes)

        colors  = ['r', 'b', 'g']
        markers = ['^', 'o', 's']
        case_labels = ['Case 1', 'Case 2', 'Case 3']

        # Initialise the two collector lists on self
        for attr in plt_attrs:
            setattr(self, attr, [])

        for i in range(self.inputraw_lstm.shape[0]):
            for ax, get_y, attr in zip(axes, data_pairs, plt_attrs):
                line = ax.plot(
                    self.inputtime / 3600, get_y(i),
                    color=colors[i], marker=markers[i],
                    markersize=3, label=case_labels[i], linestyle='none'
                )
                getattr(self, attr).append(line[0])

        for ax, (xlabel, ylabel), title in zip(axes, labels_xy, titles):
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()

        alpha, legend_locs, shrink = make_rect_args
        self.make_rect(alpha, axes, legend_locs, shrink)

        return fig


    def midpoint_plots(self):
        # Pre-compute the midpoint slices
        self.mdptT  = self.transmulthTtil_padded_dec[:, :, 14, 0]
        self.mdptcl = self.transmulthcltil_padded_dec[:, :, 14, 0]
        print(self.mdptT)
        print(self.mdptcl)

        return self._make_dual_plot(
            fig_attr   = 'figpnt',
            axes_attr  = 'axespnt',
            plt_attrs  = ['pntpltT', 'pntpltcl'],
            data_pairs = [
                lambda i: self.mdptT[i]  - 273.15,
                lambda i: self.mdptcl[i],
            ],
            labels_xy  = [
                (r'Time (hr)', r'Temperature $\left(^oC\right)$'),
                (r'Time (hr)', r'Moisture concentration $\left(\frac{mol}{m^3}\right)$'),
            ],
            titles     = ['Mid point temperature vs time',
                          'Mid point water concentration vs time'],
            make_rect_args = (0.5, ['SE', 'no'], 0.2),
        )



            
    # def midpoint_plots(self):

        
        # # Create the plot
        # self.mdptT = np.empty([self.inputraw_lstm.shape[0], 1221])
        # self.mdptT = self.transmulthTtil_padded_dec[:,:,14, 0]
        # print(self.mdptT)
        
        # self.mdptcl = np.empty([self.inputraw_lstm.shape[0], 1221])
        # self.mdptcl = self.transmulthcltil_padded_dec[:,:,14, 0]
        # print(self.mdptcl)

        
        # self.figpnt=plt.figure(figsize=(12,5))
        # gs = gridspec.GridSpec(1, 2, figure=self.figpnt, 
                          # wspace=0.4,  # Increased horizontal space between subplots
                          # left=0.08,   # Left margin
                          # right=0.96,  # Right margin
                          # bottom=0.12, # Bottom margin
                          # top=0.92)    # Top margin
    
        # # Create axes from GridSpec
        # self.axespnt = [self.figpnt.add_subplot(gs[0]), self.figpnt.add_subplot(gs[1])]
        
        # colors = ['r', 'b', 'g']
        # markers = ['^', 'o', 's']
        # labels = ['Case 1', 'Case 2', 'Case 3']
        
        # # Initialize lists to store all plot objects
        # self.pntpltT = []
        # self.pntpltcl = []
        
        # for i in range(self.inputraw_lstm.shape[0]):
            # # plot() returns a list, so we append the first element [0]
            # pltT = self.axespnt[0].plot(self.inputtime/3600, self.mdptT[i]-273.15, 
                                # color=colors[i], marker=markers[i], markersize=3, 
                                # label=labels[i], linestyle='none')
            # pltcl = self.axespnt[1].plot(self.inputtime/3600, self.mdptcl[i], 
                                # color=colors[i], marker=markers[i], markersize=3, 
                                # label=labels[i], linestyle='none')
            
            # self.pntpltT.append(pltT[0])  # Append the Line2D object
            # self.pntpltcl.append(pltcl[0])


        # self.axespnt[0].set_xlabel(r'Time (hr)')
        # self.axespnt[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        # self.axespnt[0].set_title('Mid point temperature vs time')
        # self.axespnt[1].set_xlabel(r'Time (hr)')
        # self.axespnt[1].set_ylabel(r'Moisture concentration $\left(\frac{mol}{m^3}\right)$')
        # self.axespnt[1].set_title('Mid point water concentration vs time')
        # self.axespnt[0].legend()
        # self.axespnt[1].legend()

        # self.make_rect(0.5, self.axespnt, ['SE', 'no'], 0.2)
        
        # return self.figpnt
  
    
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
        return self._make_dual_plot(
            fig_attr   = 'figavplt',
            axes_attr  = 'axesav',
            plt_attrs  = ['avpltT', 'avpltcl'],
            data_pairs = [
                lambda i: self.transmulthTtil_padded_avg[i],
                lambda i: self.transmulthMtil_padded_avg[i],
            ],
            labels_xy  = [
                (r'Time(hr)', r'Temperature $\left(^oC\right)$'),
                (r'Time(hr)', r'Moisture content (db)'),
            ],
            titles     = ['Average temperature vs time',
                          'Moisture content(db) vs time'],
            make_rect_args = (0.5, ['SE', 'NE'], 0.2),
        )
    # def avg_plots(self):

     
        # self.figavplt=plt.figure(figsize=(12,5))
        # gs = gridspec.GridSpec(1, 2, figure=self.figavplt, 
                          # wspace=0.4,  # Increased horizontal space between subplots
                          # left=0.08,   # Left margin
                          # right=0.96,  # Right margin
                          # bottom=0.12, # Bottom margin
                          # top=0.92)    # Top margin
    
        # # Create axes from GridSpec
        # self.axesav = [self.figavplt.add_subplot(gs[0]), self.figavplt.add_subplot(gs[1])]
      
        # # self.figavplt,self.axesav=plt.subplots(nrows=1,ncols=2,figsize=(12,5))
        
        # colors = ['r', 'b', 'g']
        # markers = ['^', 'o', 's']
        # labels = ['Case 1', 'Case 2', 'Case 3']
        
        # # Initialize lists to store all plot objects
        # self.avpltT = []
        # self.avpltcl = []
        
        # for i in range(self.inputraw_lstm.shape[0]):
            # # plot() returns a list, so we append the first element [0]
            # pltT = self.axesav[0].plot(self.inputtime/3600, self.transmulthTtil_padded_avg[i], 
                                # color=colors[i], marker=markers[i], markersize=3, 
                                # label=labels[i], linestyle='none')
            # pltcl = self.axesav[1].plot(self.inputtime/3600, self.transmulthMtil_padded_avg[i], 
                                # color=colors[i], marker=markers[i], markersize=3, 
                                # label=labels[i], linestyle='none')
            
            # self.avpltT.append(pltT[0])  # Append the Line2D object
            # self.avpltcl.append(pltcl[0])
        
        
        # #self.avpltT=self.axesav[0].plot(self.inputtime,self.transmulthTtil_padded_avg,'b^',markersize=4)
        # self.axesav[0].set_xlabel(r'Time(hr)')
        # self.axesav[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        # self.axesav[0].set_title('Average temperature vs time')
        # #self.avpltcl=self.axesav[1].plot(self.inputtime,self.transmulthMtil_padded_avg,'b^',markersize=4)
        # self.axesav[1].set_xlabel(r'Time(hr)')
        # self.axesav[1].set_ylabel(r'Moisture content (db)')
        # self.axesav[1].set_title('Moisture content(db) vs time')
        
        # self.make_rect(0.5, self.axesav, ['SE', 'NE'], 0.2)
        
        # return self.figavplt
    
    def phys_contour_plots(self, plot_type='T', tstind=730, clr="plasma", web=True):

        if plot_type == 'T':
            data = self.transmulthTtil_padded_dec
            data = data - 273.15
        elif plot_type == 'M':
            data = self.transmulthcltil_padded_dec
            data = data * 0.018 / (0.12 * 1596)
        else:
            raise ValueError(f"Unknown plot_type: {plot_type}")

        meshplotx = self.meshplotx
        meshploty = self.meshploty
        u1_result = self.u1_result
        u2_result = self.u2_result
        print("entered phys_contour_plots")

        if web:
            return self.contour_plot_svg(plot_type, tstind, clr,
                                         data, meshplotx, meshploty,
                                         u1_result, u2_result)
        else:
            return self.contour_plot(plot_type, tstind, clr,
                                     data, meshplotx, meshploty,
                                     u1_result, u2_result)

    # Then call it like:
    def T_contour_data(self, tstind):
        return self.phys_contour_plots('T',tstind, clr="plasma")

    def cl_contour_data(self, tstind):
        return self.phys_contour_plots('M',tstind, clr="viridis")

class BactComputations(InputComputations):
    def __init__(self):
        pass       
 
    def _setup_widgets(self):

        
        self.entry_widgets = [self.D_ref, self.T_ref, self.RH_ref, self.z_T, self.z_RH] #, 
                             # self.k_0, self.Ea, self.beta, self.awref]
        
        self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        
        self.phys_unit = None
        self.params = np.empty(9)
        self.params = [3.6, 80, 70, 12.62, 22.6]
        
    def get_aw(self): 
        # Replace negative values with 0 in the required arrays
        self.phys_unit.transmulthTtil_padded_dec = np.where(
            self.phys_unit.transmulthTtil_padded_dec < 0, 
            0, 
            self.phys_unit.transmulthTtil_padded_dec
        )

        self.phys_unit.transmulthcltil_padded_dec = np.where(
            self.phys_unit.transmulthcltil_padded_dec < 0, 
            0, 
            self.phys_unit.transmulthcltil_padded_dec
        )
        
        self.all_aw = 1-np.exp(-3e-5*(self.phys_unit.transmulthTtil_padded_dec-228.75)*(self.phys_unit.transmulthcltil_padded_dec*0.018/(0.12*1596)*100)**1.24)
        print("water activity: all", self.all_aw)
        
        self.Tdat_repack = self.phys_unit.transmulthTtil_padded_dec[:,:,14, 0] 
        self.cldat_repack = self.phys_unit.transmulthcltil_padded_dec[:,:,14, 0] 
        print("Tdat_repack: ", self.Tdat_repack)
        print("cldat_repack: ", self.cldat_repack)
        
        self.awdat_repack=self.all_aw[:,:,14,0]
        # self.awdat_repack=1-np.exp(-3e-5*(self.Tdat_repack-228.75)*(self.cldat_repack*0.018/(0.12*1596)*100)**1.24)
        print("water activity: ", self.awdat_repack) # will have 3 datasets
        

    
    def bigelow_data(self,single_data):
        # Use parameters from sliders
        Dref = single_data[1]*60
        
        Tref = single_data[2] #- 273.15  # Convert from Kelvin back to Celsius for calculation
        Zref = single_data[3]  # RH_ref (%)
        Z_T = single_data[4]  # z_T (C)
        Z_RH = single_data[5] # z_RH (%)

        #case = 0
        # self.y_deactivation = 10**((self.Tdat_repack - 273.15 - Tref) / Z_T * (self.awdat_repack * 100 - Zref) / Z_RH) # has 3 datasets
        self.D_all = 10**((self.phys_unit.transmulthTtil_padded_dec - 273.15 - Tref) / Z_T * (self.all_aw * 100 - Zref) / Z_RH) # has 3 datasets
        self.y_deactivation = self.D_all[:,:,14,0]
        # the temp part will always be negative if T-ref is 80
        # the water activity will go from positive to negative
        # once it is negative, assuming that at later times, temperature does not significantly affect water activity, 
        # you will have that lower temperatures produce more of a log reduction. 
        # (this is the point at which perhaps we need different kinetic data) 
        self.log_red_0 = np.empty([3,1221])
        self.log_red_all = np.empty([3,1221,30,60])
        
        print("D_all: ", self.D_all)
        
        for i in range(3): 
            
            self.log_red_0[i] = scipy.integrate.cumulative_trapezoid(
                self.y_deactivation[i], 
                self.inputtime[:, 0], 
                axis=0, 
                initial=0
            ) / Dref
            
            self.log_red_all[i] = scipy.integrate.cumulative_trapezoid(
                self.D_all[i], 
                self.inputtime[:, 0], 
                axis=0, 
                initial=0
            ) / Dref
        
        print("y_deactivation: ", self.y_deactivation)
        print("shape: ", self.y_deactivation.shape)
        print("log_red_0: ", self.log_red_0)
        print("shape: ", self.log_red_0.shape)
        print("log_red_all: ", self.log_red_all)
        print("shape: ", self.log_red_all.shape)   
    
    def arrhenius_data(self):
               
        k_0=3.31e48/60
        Ea=311.9e3
        beta=7.3
        awref=0.8
        # k_0=self.params[5] * 1e38 /60
        # Ea=self.params[6] *1e3
        # beta=self.params[7] 
        # awref=self.params[8] 
        
        
        self.k_arr = np.empty([3,1221])
        self.log_red_arr = np.empty([3,1221])
        # case =0
        
        for i in range(3): 
            
            self.k_arr[i]=k_0*np.exp((Ea/8.314/self.Tdat_repack[i])*beta*(awref-self.awdat_repack[i]))
            print("k_arr: ", self.k_arr)
            
            self.log_red_arr[i]=1/np.log(10)*scipy.integrate.cumulative_trapezoid(self.k_arr[i],self.inputtime[:,0],axis=0,initial=0) # to be plotted the same way as mdpt temp
            
            print("log_red_arr: ", self.log_red_arr)
        
    def predrawn_plots(self):
        
        print("=== Starting predrawn_plots ===")
    
        self.bigelow_data()
        print("bigelow_data completed")
        
        self.arrhenius_data()
        print("arrhenius_data completed")
        
        
        self.figbact=plt.figure(figsize=(12,5))
        gs = gridspec.GridSpec(1, 2, figure=self.figbact, 
                          wspace=0.4,  # Increased horizontal space between subplots
                          left=0.08,   # Left margin
                          right=0.96,  # Right margin
                          bottom=0.12, # Bottom margin
                          top=0.92)    # Top margin
    
        # Create axes from GridSpec
        self.axesbact = [self.figbact.add_subplot(gs[0]), self.figbact.add_subplot(gs[1])]
        
        #self.figpnt, self.axespnt = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))
        # print(f"Figure created: {self.figpnt}")
        # print(f"Axes created: {self.axespnt}")

        
        colors = ['r', 'b', 'g']
        markers = ['^', 'o', 's']
        labels = ['Case 1', 'Case 2', 'Case 3']
        
        # Initialize lists to store all plot objects
        self.pntpltbl = []
        self.pntpltar = []
        
        # for i in range(self.inputraw_lstm.shape[0]):
        for i in range(3):

            
            print(f"Plotting data for case {i}")
            print(f"inputtime shape: {self.inputtime.shape}")
            print(f"log_red_0 shape: {self.log_red_0.shape}")
            print(f"log_red_arr shape: {self.log_red_arr.shape}")
            # plot() returns a list, so we append the first element [0]
            blpnt = self.axesbact[0].plot(self.inputtime/3600, self.log_red_0[i], 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            arpnt = self.axesbact[1].plot(self.inputtime/3600, self.log_red_arr[i],
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            
            self.pntpltbl.append(blpnt[0])  # Append the Line2D object
            self.pntpltar.append(arpnt[0])

        
        self.axesbact[0].set_title('Bigelow Model')
        self.axesbact[1].set_title('Arrhenius Model')
        self.axesbact[0].set_xlabel(r'Time(hr)')
        self.axesbact[1].set_xlabel(r'Time(hr)')
        self.axesbact[0].set_ylabel(r'Log reduction in cfu')
        self.axesbact[1].set_ylabel(r'Log reduction in cfu')
        
        asp_ratio = self.phys_unit.mesh_aspect_ratio
        self.make_rect(asp_ratio, self.axesbact, ['NW', 'NW'], 0.2)
        
        self.midpoint_plots_widget = FigureCanvasKivyAgg(self.figbact)
        #self.add_widget(self.canvas_widget)
        
        print(f"Canvas created: {self.midpoint_plots_widget}")
        print(f"Canvas size: {self.midpoint_plots_widget.size}")
        
        return self.midpoint_plots_widget
    
    def bigelow_contour(self, tstind):
        for valspind in range(3): 
            for tstpind in range(1221): 
                
                # Validate data before contour plotting
                if np.any(np.isnan(self.log_red_all[valspind][tstpind])):
                    print(f"Warning: NaN values detected at valspind={valspind}, tstind={tstpind}. Skipping bigelow contour plot.")
                    print(f"Previous values at valspind={valspind}, tstind={tstpind-1} before they exploded: ", self.log_red_all[valspind][tstpind-1])
                    print(f"Most troublesome values of these: ", self.log_red_all[valspind,tstpind-1,25:,50:])
                    np.savetxt("bad_bigelow.csv", self.log_red_all[valspind][tstpind], delimiter=",")
                    np.savetxt("bad_temps.csv", self.phys_unit.transmulthTtil_padded_dec[valspind][tstpind], delimiter=",")
                    np.savetxt("bad_cl.csv", self.phys_unit.transmulthcltil_padded_dec[valspind][tstpind], delimiter=",")
                    return None
                    
                if np.any(np.isinf(self.log_red_all[valspind][tstpind])):
                    print(f"Warning: Inf values detected at valspind={valspind}, tstind={tstpind}. Skipping bigelow contour plot.")
                    return None

                # Check if data has sufficient variation for contouring
                # data_min = np.min(self.log_red_all[valspind][tstind])
                # data_max = np.max(self.log_red_all[valspind][tstind])
                # if np.isclose(data_min, data_max, rtol=1e-9):
                    # print(f"Warning: Uniform data at valspind={valspind}, tstind={tstind}. Skipping contour plot.")
                    # return
        
        print("Graph should have passed the checks")
        return self.contour_plot('bact', 
                                  tstind, 
                                  "plasma", 
                                  1e8/(10**self.log_red_all), 
                                  self.phys_unit.meshplotx, 
                                  self.phys_unit.meshploty, 
                                  self.phys_unit.u1_result, 
                                  self.phys_unit.u2_result)
        
    def aw_contour(self, tstind): 
        for valspind in range(3): 
            for tstpind in range(1221): 
                
                # Validate data before contour plotting
                if np.any(np.isnan(self.all_aw[valspind][tstpind])):
                    print(f"Warning: NaN values detected at valspind={valspind}, tstind={tstpind}. Skipping aw contour plot.")
                    print(f"Previous values at valspind={valspind}, tstind={tstpind-1} before they exploded: ", self.all_aw[valspind][tstpind-1])
                    print(f"Most troublesome values of these: ", self.all_aw[valspind,tstpind-1,25:,50:])
                    np.savetxt("bad_aw.csv", self.all_aw[valspind][tstpind], delimiter=",")
                    np.savetxt("bad_temps.csv", self.phys_unit.transmulthTtil_padded_dec[valspind][tstpind], delimiter=",")
                    np.savetxt("bad_cl.csv", self.phys_unit.transmulthcltil_padded_dec[valspind][tstpind], delimiter=",")
                    return None
                    
                if np.any(np.isinf(self.all_aw[valspind][tstpind])):
                    print(f"Warning: Inf values detected at valspind={valspind}, tstind={tstpind}. Skipping aw contour plot.")
                    return None

                # Check if data has sufficient variation for contouring
                # data_min = np.min(self.all_aw[valspind][tstind])
                # data_max = np.max(self.all_aw[valspind][tstind])
                # if np.isclose(data_min, data_max, rtol=1e-9):
                    # print(f"Warning: Uniform data at valspind={valspind}, tstind={tstind}. Skipping contour plot.")
                    # return
        print("Graph should have passed the checks")
        return self.contour_plot('aw', 
                                  tstind, 
                                  "plasma", 
                                  self.all_aw, 
                                  self.phys_unit.meshplotx, 
                                  self.phys_unit.meshploty, 
                                  self.phys_unit.u1_result, 
                                  self.phys_unit.u2_result)
        
    
    def update_plots(self, instance=None):
        
        for i in range(len(self.pntpltbl)):
            self.pntpltbl[i].set_data(self.inputtime/3600, self.log_red_0[i])
            self.pntpltar[i].set_data(self.inputtime/3600, self.log_red_arr[i])

        # Recalculate limits and update views for all axes
        for ax in [self.axesbact[0], self.axesbact[1]]:
            ax.relim()
            ax.autoscale_view()
        
        # Single draw call for the entire figure
        #self.avg_plots_widget.draw()
        self.midpoint_plots_widget.draw()
        right_offset = self.axesbact[1].get_position()
        left_offset = self.axesbact[0].get_position()
        print("right offset: ", right_offset, " left offset: ", left_offset)
        
        self.bigelow_contour(730)
        self.aw_contour(730)
        print("Both graphs should have been updated to reflect the new cases")

        
        x=1
    
    def on_compute_button(self, instance):

        self.process_data()
        self.get_aw()
        self.bigelow_data()
        self.arrhenius_data()
                
        self.update_plots(instance)
     
     

        
@app.route("/")
def index():
    return render_template("basic-gui.html")

@app.route('/plot/<plot_type>/<int:tstind>')
def get_plot(plot_type, tstind):
    if plot_type not in ('T', 'M'):
        return "Invalid plot type", 400

    clr = "plasma" if plot_type == 'T' else "viridis"
    svg = model.phys_contour_plots(plot_type, tstind, clr=clr, web=True)
    return Response(svg, mimetype='image/svg+xml')
 
def to_tstind(tmstp): 
    tmstp = tmstp*3600
    tstind = tmstp if tmstp in range(0,201) else (200+(tmstp-200)/5 if tmstp<2010 else (200+361+(tmstp-2020)/20 if tmstp<10050 else 200+361+400+(tmstp-10100)/100   ))
    tstind = int(round(tstind, 0))
    return tstind     

def to_tmstp(tstind): 
    inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
    
    return (int(inputtime[tstind,0]))/3600 
    
@app.route("/plotcont", methods=["GET"])
def timed_contour_plot():
    try:
        tstmp = int(request.args.get("tstmp", 1.5))
        tstind = to_tstind(tstmp)

        plots = {
            'plot-container-T': phys.phys_contour_plots('T', tstind, clr='plasma', web=True),
            'plot-container-M': phys.phys_contour_plots('M', tstind, clr='viridis', web=True),
        }

        return jsonify({"status": "ok", "plots": plots})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/compute", methods=["POST"])
def compute():
    try:
        payload = request.get_json()
        multi_data = payload["data"]  # [range][case], shape [5][3]
        single_data = payload["singleData"]  # flat array [customRange6, 7, 8, ...]
        print("Received single_data:", single_data)

        # Convert to numpy array for PhysModel
        multi_data_np = np.array(multi_data, dtype=float)
        
        multi_data_np[0] += 273
        print("Received multi_data shape:", multi_data_np.shape)

        # phys.preload_files()
        phys.predict_T_cl(multi_data_np)
        phys.predict_u1_u2()

        fig = phys.midpoint_plots()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        
        phys.avg_data()
        

        plots = {
            'plot-container-T': phys.phys_contour_plots('T', 730, clr='plasma', web=True),
            'plot-container-M': phys.phys_contour_plots('M', 730, clr='viridis', web=True),
            # add other plot types here with their own functions, e.g.:
            # 'plot-container-scatter': phys.some_other_plot_svg(),
        }
        print("plots keys:", list(plots.keys()))
        for k, v in plots.items():
            print(f"  {k}: type={type(v)}, length={len(v) if v else 'None'}, preview={str(v)[:100] if v else 'None'}")
            
            
        bact.get_aw()
        # bact.bigelow_data(single_data)


        return jsonify({
            "status": "ok",
            "plot": img_b64,
            "plots": plots
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500
        
phys = PhysComputations()
phys.preload_files()
bact = BactComputations()
bact.phys_unit = phys
if __name__ == "__main__":
    app.run(debug=True)
    
