import kivy.app as ky
from kivy.config import Config
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
import matplotlib.pyplot as plt
from kivy_garden.matplotlib import FigureCanvasKivyAgg
import matplotlib.patches as patches

import numpy as np
from numpy.random import default_rng
import scipy 
import matplotlib as mpl
from matplotlib import gridspec

from kivy.clock import Clock
import time
from functools import wraps

from loadwclasses import NDStandardScaler, PhysModel
from components import WrappingLabel, ComputeButton, LockBox, RadioBoxFormat, SimpleSlider, slider_format, number_input_format, WarningBox, InputUnit, ScalableLeftSide, GraphTab, RightSide
from kivy.lang import Builder
# Load a specific .kv file
# Builder.load_file("rules17.kv")

class BactUnit(InputUnit):        
 
    def _setup_widgets(self):
        # All widgets now have explicit heights set in .kv file
        self.remove_widget(self.inputSlider)
        self.D_ref = SimpleSlider('D_ref (min)', 0.01, 1.0, 0.06, 0.01)        
        self.T_ref = SimpleSlider(r'T_ref (C)', 50, 127, 80, 1)
        self.RH_ref = SimpleSlider('RH_ref (%)', 25, 100, 70, 5)       
        self.z_T = SimpleSlider('z_T (C)', 0.30, 20, 12.62, 0.02)
        self.z_RH = SimpleSlider('z_RH (%)', 5, 100, 22.6, 0.2)
        
        self.k_0 = number_input_format('k_0 (e48, in s)', 1, 5, 3.31, 0.01)
        self.Ea = number_input_format('Ea (e3, in J)', 300, 500, 311.9, 0.2)
        self.beta = SimpleSlider('beta', 5, 10, 7.3, 0.1)
        self.awref = SimpleSlider('awref', 0.1, 1, 0.8, 0.1)
        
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
        
    
    def process_data(self):
        
        # inputraw=np.array([T,RH,hT,h,w])
        self.params = np.empty(len(self.entry_widgets))
        for i in range(len(self.entry_widgets)):
            if isinstance(self.entry_widgets[i], SimpleSlider): 
                
                self.params[i] = self.entry_widgets[i].ids.inslider.value

                #print(widg.ids.inslider.value)
            elif isinstance(self.entry_widgets[i], number_input_format): 
                self.params[i] = float(self.entry_widgets[i].ids.text_input.text)

        #self.params[0] += 273
        print(self.params)        

        return self.params
    
    def bigelow_data(self):
        # Use parameters from sliders
        Dref = self.params[0] * 60  # Convert D_ref from minutes to seconds
        Tref = self.params[1] #- 273.15  # Convert from Kelvin back to Celsius for calculation
        Zref = self.params[2]  # RH_ref (%)
        Z_T = self.params[3]  # z_T (C)
        Z_RH = self.params[4]  # z_RH (%)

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

        
        right_offset = self.axesbact[1].get_position()
        left_offset = self.axesbact[0].get_position()
        bboxes = [left_offset, right_offset] 
        print("right offset: ", right_offset, " left offset: ", left_offset)
        
        # for ease, we will say each plot is from 0 to 1 in both directions. 
        rel_pos_center = np.array([0.2, 0.8])
        self.asp_ratio = self.phys_unit.mesh_aspect_ratio
        print("aspect ratio ", self.asp_ratio)
        rel_dims = np.array([0.2, self.asp_ratio*0.2])
        # rel_xy0 = np.array(rel_pos_center) - 0.5*np.array(rel_dims)
        rel_xy0 = rel_pos_center - 0.5*rel_dims
        print("relative position to a singular graph: ", rel_xy0)
        
        # graph_dims = [[bboxes[0].x1-bboxes[0].x0, bboxes[0].y1-bboxes[0].y0], 
                      # [bboxes[1].x1-bboxes[1].x0, bboxes[1].y1-bboxes[1].y0]] # though these should be the same
                      
        graph_dims = np.array([bboxes[0].x1-bboxes[0].x0, bboxes[0].y1-bboxes[0].y0])
        
        input_rect_xy = graph_dims*rel_xy0
        input_rect_dims = graph_dims*rel_dims
        
        rect = patches.Rectangle((input_rect_xy[0], input_rect_xy[1]), input_rect_dims[0], input_rect_dims[1], 
                                    linewidth=1.5, edgecolor='black', 
                                    facecolor='lightgray', alpha=0.4)
                                    
        self.axesbact[0].add_patch(rect)
                     
       
        
        
        
        
        
        # bboxes = [0, right_offset]
        # #for ax_idx, ax in enumerate(self.axesbact):
        # for ax in range(2): 
            # # Get the position of the main axes in figure coordinates
            
            # #bbox = ax.get_position()
            # bbox = self.axesbact[ax].get_position()            
            # # Create inset in top-right corner of each subplot
            # # Adjust position relative to each subplot's location
            # inset_width = 0.20
            # inset_height = 0.10
            # inset_x = bboxes[ax] + inset_width + 0.02  # 0.02 margin from right edge
            # inset_y = bbox.y1 - inset_height - 0.02  # 0.02 margin from top edge
            
            # # inset_x = bbox.x1 - inset_width - 0.02  # 0.02 margin from right edge
            # # inset_y = bbox.y1 - inset_height - 0.02  # 0.02 margin from top edge
            
            # inset_ax = self.figbact.add_axes([inset_x, inset_y, inset_width, inset_height])
            # inset_ax.set_xlim(0, 1)
            # inset_ax.set_ylim(0, 1)
            # inset_ax.set_aspect('equal')
            # inset_ax.axis('off')
            
            # # Draw the rectangle representing the 2D space
            # rect = patches.Rectangle((0.1, 0.1), 0.8, 0.8, 
                                    # linewidth=1.5, edgecolor='black', 
                                    # facecolor='lightgray', alpha=0.4)
            # inset_ax.add_patch(rect)
            
            # # Draw the midpoint
            # midpoint_x, midpoint_y = 0.5, 0.5
            # inset_ax.plot(midpoint_x, midpoint_y, 'ro', markersize=6, 
                         # markeredgecolor='darkred', markeredgewidth=1.5, zorder=5)
            
            # # Add label
            # inset_ax.text(midpoint_x, midpoint_y - 0.18, 'Midpoint', 
                         # ha='center', fontsize=7, fontweight='bold')    
        
       
        
    
        self.axesbact[0].set_title('Bigelow Model')
        self.axesbact[1].set_title('Arrhenius Model')
        self.axesbact[0].set_xlabel(r'Time(hr)')
        self.axesbact[1].set_xlabel(r'Time(hr)')
        self.axesbact[0].set_ylabel(r'Log reduction in cfu')
        self.axesbact[1].set_ylabel(r'Log reduction in cfu')
        
        
    
       
    
        # plt.tight_layout()
        
        # Create canvas and add to widget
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
     
     
class BactTab(GraphTab): # instantiated automatically when RightSide is created
    def __init__(self, name=None, **kwargs):

        super().__init__(**kwargs)
        
        self.timestamp = SimpleSlider("Time (hrs)", 0, 10, self.to_tmstp(730), 0.1) #
        
        
        self.bactUnit = None
    
    def to_tstind(self,tmstp): 
        tmstp = tmstp*3600
        tstind = tmstp if tmstp in range(0,201) else (200+(tmstp-200)/5 if tmstp<2010 else (200+361+(tmstp-2020)/20 if tmstp<10050 else 200+361+400+(tmstp-10100)/100   ))
        tstind = int(round(tstind, 0))
        return tstind 
        
    def to_tmstp(self,tstind): 
        inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        
        return (int(inputtime[tstind,0]))/3600
    
    def add_graphs(self, graph1, graph3, graph4): # and also the timestamp slider
        """Call this method to add a graph after construction"""
        graph1.size_hint = (1, 1)
        # graph2.size_hint = (1, 1)
        self.ids.graph1_container.add_widget(graph1)   
        # self.ids.graph2_container.add_widget(graph2)   
        self.ids.graph3_container.add_widget(graph3)
        
        self.ids.graph3_container.add_widget(self.timestamp)
        # self.timestamp.remove_widget(self.timestamp.ids.locked1)
        # self.timestamp.remove_widget(self.timestamp.ids.locked2)
        self.ids.graph4_container.add_widget(graph4)
        self.timestamp.ids.inslider.bind(value=self.on_timestamp_change)
        
    def on_timestamp_change(self, instance, value):
        """Called when slider value changes"""
        tmstp = int(value)
        # self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        # indexed by 1 for 0 to 200, then by 5 up to 2005, then 2020, then indexed by 20 up to 10020, then 10100, then indexed by 100 
        tstind = self.to_tstind(tmstp)
        
        print ("\nTimestamp: ", tmstp, "\nIndex: ", tstind)
        if self.bactUnit:
            self.bactUnit.bigelow_contour(tstind)
            self.bactUnit.aw_contour(tstind)
            # self.physUnit.cl_contour_data(tstind)
        print ("on_timestamp_change for BactTab has finished")
   
    