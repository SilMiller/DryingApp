import os
#os.environ['KIVY_NO_CONSOLELOG'] = '1'  # Disable console logging entirely
from kivy.config import Config
Config.set('kivy', 'log_level', 'debug')
import kivy.app as ky
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
import matplotlib.pyplot as plt
from kivy_garden.matplotlib import FigureCanvasKivyAgg

import numpy as np
from numpy.random import default_rng
import scipy 
import matplotlib as mpl
from matplotlib import gridspec

from kivy.clock import Clock
import time
from functools import wraps

from safety import BactUnit
from loadwclasses import NDStandardScaler, PhysModel
from components import WrappingLabel, ComputeButton, LockBox, RadioBoxFormat, SimpleSlider, slider_format, number_input_format, WarningBox, InputUnit, ScalableLeftSide, GraphTab, RightSide
from kivy.lang import Builder
# Load a specific .kv file
Builder.load_file("rules17.kv")

runnable = True

class PhysUnit(InputUnit):        
    def __init__(self, **kwargs):
        # Pass use_radio_box=True to enable radio box
        super().__init__(use_radio_box=True, **kwargs)
    
    def _setup_widgets(self): # done in contruction 
        # All widgets now have explicit heights set in .kv file
        self.remove_widget(self.inputSlider)
        
        self.Tb = slider_format(r'Drying temperature (C)', 40, 75, 60, 1)        
        self.rh = slider_format('RH (%)', 0.0, 10.0, 1.0, 0.1)      
        self.ht = slider_format('Heat transfer coeff (W/m^2K)', 15, 75, 40, 1)   
        self.th = slider_format('Thickness (cm)', 0.5, 3, 1, 0.1)        
        self.wi = slider_format('Width (cm)', 2.0, 7.0, 4.0, 0.1)

        #self.shape = radio_box_format()
        
        print(f"Type of self.rh: {type(self.rh)}")
        print(f"Type of self.Tb: {type(self.Tb)}")
        
        self.entry_widgets = [self.Tb, self.rh, self.ht, self.th, self.wi]
        
        for i, widget in enumerate(self.entry_widgets):
            self.entry_widgets[i].set_radio_box(self.options)
            print(f"entry_widgets[{i}]: {type(widget)} - {widget}")        
      
    
    def preload_files(self):
        self.predictor = PhysModel()
        
    
    def process_multi_data(self):

        # inputraw=np.array([T,RH,hT,h,w])
        self.param_sets = np.empty([5,3])
        for i in range(5):
            if isinstance(self.entry_widgets[i], slider_format): 
                
                self.param_sets[i] = self.entry_widgets[i].all_vals()
                
                print(self.entry_widgets[i].all_vals())

                #print(widg.ids.inslider.value)
                           
            

        self.param_sets[0] += 273
        print(self.param_sets)        
        return self.param_sets
    
    
    def process_data(self):

        # inputraw=np.array([T,RH,hT,h,w])
        self.params = np.empty(5)
        for i in range(5):
            if isinstance(self.entry_widgets[i], slider_format): 
                
                #self.params[i] = self.entry_widgets[i].ids.inslider.value
                self.params[i] = self.entry_widgets[i].all_vals()[2]
                print(self.entry_widgets[i].all_vals())

                #print(widg.ids.inslider.value)
            elif isinstance(self.entry_widgets[i], number_input_format): 
                self.params[i] = float(self.entry_widgets[i].ids.text_input.text)
                
            

        self.params[0] += 273
        print(self.params)        
        return self.params
    
    def predict_T_cl(self):
        
        self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        self.params = self.process_data()
        self.param_sets = self.process_multi_data()
        print("shape: ", self.param_sets.shape)
               
        #self.inputraw_lstm = self.predictor.input_array(self.params, self.inputtime)
        self.inputraw_lstm = self.predictor.input_array_sets(self.param_sets, self.inputtime)
        
        print("inputraw_lstm shape: ", self.inputraw_lstm.shape)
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
        
        
        # Create GridSpec: 2 plots + colorbar space
        # gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1, 1], wspace=0.3)
        # ax = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
        # setattr(self, ax_attr, ax)
        # cbar_ax = fig.add_subplot(gs[2])
        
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

        
        # plt.tight_layout()
        
        # Create canvas and add to widget
        self.midpoint_plots_widget = FigureCanvasKivyAgg(self.figpnt)
        #self.add_widget(self.canvas_widget)
        return self.midpoint_plots_widget

        
    def avg_data(self): 
        self.meshplotx,self.meshploty=np.empty([self.inputraw_lstm.shape[0],30,60]),np.empty([self.inputraw_lstm.shape[0],30,60])
        for mshind in range(self.inputraw_lstm.shape[0]):
            linsptrialy=np.linspace(0,self.inputraw_lstm[(mshind),0,3]/100,30)
            linsptrialx=np.linspace(0,self.inputraw_lstm[(mshind),0,4]/200,60)
            self.meshplotx[mshind],self.meshploty[mshind]=np.meshgrid(linsptrialx,linsptrialy)
        
        
        self.transmulthTtil_padded_avg,self.transmulthMtil_padded_avg=np.empty([self.inputraw_lstm.shape[0],1221]),np.empty([self.inputraw_lstm.shape[0],1221])
        
 
        for csind in range(self.inputraw_lstm.shape[0]):
            area=scipy.integrate.simpson(scipy.integrate.simpson(np.ones_like(self.meshplotx[csind]), self.meshploty[csind], axis=0), self.meshplotx[csind,0], axis=0)
            for tind in range(1221):
     
                self.transmulthTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(self.transmulthTtil_padded_dec[csind,tind], self.meshploty[csind], axis=0), self.meshplotx[csind,0], axis=0)/area
               
                self.transmulthMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(self.transmulthcltil_padded_dec[csind,tind]*0.018/(0.12*1596), self.meshploty[csind], axis=0), self.meshplotx[csind,0], axis=0)/area
               
            print(csind)
    
    def avg_plots(self):

        self.graphTab=BoxLayout(orientation='vertical', size_hint=(1, 0.1))
      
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
        
        #plt.tight_layout()
        
        # Create canvas and add to widget
        self.avg_plots_widget = FigureCanvasKivyAgg(self.figavplt)
        #self.add_widget(self.canvas_widget)
        return self.avg_plots_widget
    
    def contour_plot(self, plot_type='T', tstind=730, clr="plasma"):
        plot_unit = '(°C)' if (plot_type == 'T') else ('(% dry basis)' if plot_type == 'cl' else "")
        
        fig_attr = 'figcon' + plot_type
        ax_attr = 'axcon' + plot_type
        widget_attr = 'cont' + plot_type + '_widget'
        con_attr = 'con' + plot_type
        dispcon_attr = 'dispcon' + plot_type
        cbar_attr = 'cbar' + plot_type
        
        colors = ['r', 'b', 'g']
        
        # Scale data
        if plot_type == 'T':
            data = self.transmulthTtil_padded_dec
            data = data - 273.15
            offset = 0  # Convert K to C for temperature
            # def scale(data): 
                # return data -273.15
            
        elif plot_type == 'cl':
            data = self.transmulthcltil_padded_dec  # or whatever your cl data is called
            data = data*0.018/(0.12*1596)
            offset = 0  # No conversion needed
            # def scale(data): 
                # return data*0.018/(0.12*1596)

        else:
            raise ValueError(f"Unknown plot_type: {plot_type}")
        
        # Clear or create figure
        if hasattr(self, fig_attr) and getattr(self, fig_attr) is not None:
            getattr(self, fig_attr).clear()
        else:
            setattr(self, fig_attr, plt.figure(figsize=(16, 6))) # previously 2*self.num_sets
        
        fig = getattr(self, fig_attr)
        
        # Create GridSpec: 2 plots + colorbar space
        gs = gridspec.GridSpec(self.num_sets, 1, figure=fig, hspace = 0.3)
        
        # Store axes for all rows
        ax_list = []
        con_list = []
        dispcon_list = []
        cbar_list = []
        
        # Loop through each dataset
        for valspind in range(self.num_sets):
            inner_gs = gridspec.GridSpecFromSubplotSpec(
                2, 3, 
                subplot_spec=gs[valspind],
                width_ratios=[1, 1, 0.05],
                height_ratios=[0.1, 1],
                wspace=0.3,
                hspace=0.3
                )
        
            # Add text label above the plots
            text_ax = fig.add_subplot(inner_gs[0, :])
            text_ax.text(0.5, 0.5, f"Dataset {valspind + 1}", 
                        ha='center', va='center', 
                        fontsize=12, fontweight='bold', color=colors[valspind])
            text_ax.axis('off') 
           
            # Create axes for this row
            ax_row = [fig.add_subplot(inner_gs[1, 0]), 
                      fig.add_subplot(inner_gs[1, 1])]
            cbar_ax = fig.add_subplot(inner_gs[1, 2])
            ax_list.append(ax_row)
            
            # Calculate color scale for this dataset
            vmin = np.min(data[valspind][tstind] + offset)
            vmax = np.max(data[valspind][tstind] + offset)
            levels = np.linspace(vmin, vmax, 21)
            
            # Create contour plot without deformation
            con = ax_row[0].contourf(self.meshplotx[0] * 100, 
                                     self.meshploty[valspind] * 100, 
                                     data[valspind][tstind] + offset, 
                                     cmap=clr, levels=levels)
            con_list.append(con)
            
            # Create contour plot with deformation
            dispcon = ax_row[1].contourf(
                self.meshplotx[valspind] * 100 + self.u1_result[valspind][tstind] * 100,
                self.meshploty[valspind] * 100 + self.u2_result[valspind][tstind] * 100,
                data[valspind][tstind] + offset,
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
            
            # Add titles (only on top row)
            
            ax_row[0].set_title(f"{plot_type} {plot_unit} map without deformation")
            ax_row[1].set_title(f"{plot_type} {plot_unit} map with deformation")
            
            # Add row label on the left
            # ax_row[0].set_ylabel(f"Dataset {valspind + 1}", fontsize=10, fontweight='bold')
            # Add dataset label as a row title (centered above the left plot)
            # ax_row[0].text(-0.15, 0.5, f"Dataset {valspind + 1}", 
                           # transform=ax_row[0].transAxes,
                           # fontsize=11, fontweight='bold',
                           # verticalalignment='top', #rotation=90, 
                           # horizontalalignment='center'
                           # )
            
            # Add colorbar for this row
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
        else:
            getattr(self, widget_attr).draw()
        
        return getattr(self, widget_attr)

    # Then call it like:
    def T_contour_data(self, tstind):
        return self.contour_plot('T',tstind, clr="plasma")

    def cl_contour_data(self, tstind):
        return self.contour_plot('cl',tstind, clr="viridis")
 
    def update_plots(self, instance=None):
 

        # Update all midpoint plots
        for i in range(len(self.pntpltT)):
            self.pntpltT[i].set_data(self.inputtime/3600, self.transmulthTtil_padded_dec[i,:,14, 0]-273)
            self.pntpltcl[i].set_data(self.inputtime/3600, self.transmulthcltil_padded_dec[i,:,14, 0])
    
            self.avpltT[i].set_data(self.inputtime/3600,self.transmulthTtil_padded_avg[i])
            self.avpltcl[i].set_data(self.inputtime/3600,self.transmulthMtil_padded_avg[i])
    
        # Recalculate limits and update views for all axes
        for ax in [self.axesav[0], self.axesav[1], self.axespnt[0], self.axespnt[1]]:
            ax.relim()
            ax.autoscale_view()
        
        # Single draw call for the entire figure
        self.avg_plots_widget.draw()
        self.midpoint_plots_widget.draw()
        
        # Contour plots 
        
        self.T_contour_data(730)
        self.cl_contour_data(730) # change to use factor of *0.018/(0.12*1596)
    
    def timed_computation(func):
        """Decorator to time and schedule computations"""
        @wraps(func)
        def wrapper(self, instance):
            instance.disabled = True
            start_time = time.time()
            
            def do_work(dt):
                try:
                    func(self, instance)
                    elapsed = time.time() - start_time
                    print(f"{func.__name__} took {elapsed:.3f} seconds")
                finally:
                    instance.disabled = False
            
            Clock.schedule_once(do_work, 0)
    
        return wrapper
    
    @timed_computation
    def on_compute_button(self, instance):
        #global runnable = false 
        #self.compute.is_loading = True
        
        self.predict_T_cl() #updates the prediction results
        self.avg_data() #updates the data that needs to be plotted
        
        
        self.update_plots(instance)

   

class PhysTab(GraphTab): # instantiated automatically when RightSide is created
    def __init__(self, name=None, **kwargs):

        super().__init__(**kwargs)
        
        self.timestamp = SimpleSlider("Time (hrs)", 0, 10, self.to_tmstp(730), 0.1) #
        
        
        self.physUnit = None
    
    def to_tstind(self,tmstp): 
        tmstp = tmstp*3600
        tstind = tmstp if tmstp in range(0,201) else (200+(tmstp-200)/5 if tmstp<2010 else (200+361+(tmstp-2020)/20 if tmstp<10050 else 200+361+400+(tmstp-10100)/100   ))
        tstind = int(round(tstind, 0))
        return tstind 
        
    def to_tmstp(self,tstind): 
        inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        
        return (int(inputtime[tstind,0]))/3600
    
    def add_graphs(self, graph1, graph2, graph3, graph4): # and also the timestamp slider
        """Call this method to add a graph after construction"""
        graph1.size_hint = (1, 1)
        graph2.size_hint = (1, 1)
        self.ids.graph1_container.add_widget(graph1)   
        self.ids.graph2_container.add_widget(graph2)   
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
        if self.physUnit:
            self.physUnit.T_contour_data(tstind)
            self.physUnit.cl_contour_data(tstind)
   
    
class DryingGuiApp(ky.App):       
    def build(self):
               
        left = ScalableLeftSide()
        phys = left.ids.entry
        bact = left.ids.bact_entry
        
        phys.preload_files()
        phys.predict_T_cl()
        phys.predict_u1_u2()
        phys.avg_data()
        graph1 = phys.midpoint_plots()
        graph2 = phys.avg_plots()
        # still no timestamp slider yet - using a default value
        
        graph3 = phys.T_contour_data(730)
        graph4 = phys.cl_contour_data(730)
         
        tabs = RightSide()
        tabs.ids.physics.physUnit = phys
        tabs.ids.physics.add_graphs(graph1, graph2, graph3, graph4)
        # now there's a timestamp slider
       
        # tabs.ids.physics.timestamp.bind(value=on_slider_change(tabs.ids.physics.get_tstind()))
        bact.phys_unit = phys
        bact.get_aw()
        
        print("=== About to create bacterial plot ===")
        graph5 = bact.predrawn_plots()
        print(f"graph5 returned: {graph5}")

        print("=== About to add graph to bacterial tab ===")
        tabs.ids.bacterial.add_graphs(graph5)
        print("=== Graph added ===")
        
        


        layout = BoxLayout(orientation='horizontal', padding=20, spacing=20)
        layout.add_widget(left)
        layout.add_widget(tabs)

        return layout

    def on_text_change(self, instance, text):
        if text:
            self.hello_label.text = f"You typed: {text}"
        else:
            self.hello_label.text = "Text input is empty"

# Run the app
if __name__ == '__main__':
    # minimum log level which is what you need to not see kivy's default info logs
    # Config.set('kivy', 'log_level', 'info')
    
    # apply all these changes
    # Config.write()

    DryingGuiApp().run()
    