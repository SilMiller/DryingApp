import os
# os.environ['KIVY_NO_CONSOLELOG'] = '1'  # Disable console logging entirely
from kivy.config import Config
Config.set('kivy', 'log_level', 'debug')
import kivy.app as ky
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy_garden.matplotlib import FigureCanvasKivyAgg

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import default_rng
import scipy 
import matplotlib as mpl
from matplotlib import gridspec

from kivy.clock import Clock
import time
from functools import wraps

from safety import BactUnit
from computations_graphs import PhysComputations
from loadwclasses import NDStandardScaler, PhysModel
from components import WrappingLabel, ComputeButton, LockBox, RadioBoxFormat, SimpleSlider, slider_format, number_input_format, WarningBox, InputUnit, ScalableLeftSide, GraphTab, RightSide
from kivy.lang import Builder
# Load a specific .kv file
Builder.load_file("rules17.kv")

runnable = True


class PhysUnit(InputUnit, PhysComputations):        
    def __init__(self, **kwargs):
        # Pass use_radio_box=True to enable radio box
        super().__init__(use_radio_box=True, **kwargs)
    
    def _setup_widgets(self): # done in contruction 
        # All widgets now have explicit heights set in .kv file
        self.remove_widget(self.inputSlider)
        
        self.Tb = slider_format(r'Drying temperature (C)', 40, 75, 60, 1)        
        self.rh = slider_format('RH (%)', 0.1, 10.0, 1.0, 0.1)      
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
        
        
        self.param_sets = self.process_multi_data()
        print("shape: ", self.param_sets.shape)
        
        PhysComputations.predict_T_cl(self, self.param_sets)
             
    def midpoint_plots(self):
        PhysComputations.midpoint_plots(self)


        self.midpoint_plots_widget = FigureCanvasKivyAgg(self.figpnt)
        #self.add_widget(self.canvas_widget)
        return self.midpoint_plots_widget

    
    def avg_plots(self):
        self.graphTab=BoxLayout(orientation='vertical', size_hint=(1, 0.1))
        PhysComputations.avg_plots(self)
        self.avg_plots_widget = FigureCanvasKivyAgg(self.figavplt)
        #self.add_widget(self.canvas_widget)
        return self.avg_plots_widget
    
 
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
        self.predict_u1_u2()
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
        tabs.ids.physics.physUnit = phys #to connect the tab to the input unit
        tabs.ids.physics.add_graphs(graph1, graph2, graph3, graph4)
        # now there's a timestamp slider
       
        # tabs.ids.physics.timestamp.bind(value=on_slider_change(tabs.ids.physics.get_tstind()))
        bact.phys_unit = phys
        bact.get_aw()
        
        tabs.ids.bacterial.bactUnit = bact #to connect the tab to the input unit
        print("=== About to create bacterial plot ===")
        bact_graph1 = bact.predrawn_plots() # 2 will be the aw midpoint graph
        bact_graph3 = bact.bigelow_contour(730)
        bact_graph4 = bact.aw_contour(730)
        print(f"graph5 returned: {graph1}")

        print("=== About to add graph to bacterial tab ===")
        tabs.ids.bacterial.add_graphs(bact_graph1, bact_graph3, bact_graph4)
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
    