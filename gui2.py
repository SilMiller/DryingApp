import kivy.app as ky
from kivy.config import Config
from kivy.uix.label import Label
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.slider import Slider
from kivy.uix.textinput import TextInput
from kivy.uix.tabbedpanel import TabbedPanel, TabbedPanelItem
from kivy.uix.gridlayout import GridLayout
from kivy.uix.togglebutton import ToggleButton
from kivy.uix.scrollview import ScrollView
import matplotlib.pyplot as plt
from kivy_garden.matplotlib import FigureCanvasKivyAgg
from kivy.properties import BooleanProperty
from kivy.properties import StringProperty
import numpy as np
from numpy.random import default_rng
import scipy 
import matplotlib as mpl
from matplotlib import gridspec

from kivy.clock import Clock
import time
from functools import wraps

from genericBigelow0 import bactComputation, singlePtData
from loadwclasses import NDStandardScaler, PhysModel
from kivy.lang import Builder
# Load a specific .kv file
Builder.load_file("rules17.kv")

runnable = True

class WrappingLabel(Label):
    pass

class ComputeButton(Button): 
    is_loading = BooleanProperty(False)
    input1_valid = BooleanProperty(True)
    

    
class LockBox(Button):
    def __init__(self, **kwargs): 
        super().__init__(**kwargs)
        self.bind(on_press=self.on_lock_button)
    def on_lock_button(self, instance):
        self.text = "Reset"

class RadioBoxFormat(BoxLayout):
    def on_case_selected(self, button):
        """Called when any case button is pressed"""
        print(f"Active case: {button.text}")
    
    def get_selected_case(self):
        """Returns the currently selected case"""
        for child in self.ids.radio_layout.children:
            if child.state == 'down':
                return child.text
        return None

class SimpleSlider(BoxLayout):
    def __init__(self, namee='Value', left=0, right=9, default=5, increment=0.1, **kwargs):
        super().__init__(**kwargs)
        
        self.namee = namee
        
        # Set parameter-dependent properties after .kv has created the widgets
        self.ids.min_label.text = str(left)
        self.ids.max_label.text = str(right)
        self.ids.value_label.text = namee + ': ' + str(default)
        
        self.ids.inslider.min = left
        self.ids.inslider.max = right
        self.ids.inslider.value = default
        self.ids.inslider.step = increment
        
        # Bind the slider change event
        self.ids.inslider.bind(value=self.on_slider_change)
    
    def on_slider_change(self, instance, value):
        self.ids.value_label.text = self.namee + ': ' + str(round(float(self.ids.inslider.value), 1))
    

class slider_format(BoxLayout):
    active_label = StringProperty('valnow')
    
    def __init__(self, namee='Value', left=0, right=9, default=5, increment=0.1, radio_box=None, **kwargs):
        super().__init__(**kwargs)
        
        self.namee = namee
        
        self.radio_box = radio_box
        
        # Set parameter-dependent properties after .kv has created the widgets
        self.ids.min_label.text = str(left)
        self.ids.max_label.text = str(right)
        self.ids.value_label.text = namee + ': ' #+ str(default)
        self.ids.valnow.text = str(default)
        
        self.ids.locked1.text = str(default)
        self.ids.locked2.text = str(default)
        
        self.locked_vals = [3]
        
        self.ids.inslider.min = left
        self.ids.inslider.max = right
        self.ids.inslider.value = default
        self.ids.inslider.step = increment
        
        # Bind the slider change event
        self.ids.inslider.bind(value=self.on_slider_change)

    def set_radio_box(self, radio_box):
        """Set the radio box reference and bind to case changes"""
        self.radio_box = radio_box
        # Bind to radio box changes to update the active label
        if self.radio_box:
            # Bind to each toggle button in the radio box
            for child in self.radio_box.ids.radio_layout.children:
                child.bind(state=self.on_radio_change)
    
    def on_radio_change(self, instance, value):
        """Called when radio box selection changes"""
        if value == 'down':  # Only respond when button is pressed
            selected_case = self.radio_box.get_selected_case()
            
            if selected_case == '1':
                self.active_label = 'valnow'
            elif selected_case == '2':
                self.active_label = 'locked1'
            elif selected_case == '3':
                self.active_label = 'locked2'

    def on_slider_change(self, instance, value):
        self.ids.value_label.text = self.namee + ': ' #+ str(round(float(self.ids.inslider.value), 1))
        rounded_value = str(round(float(self.ids.inslider.value), 1))
        
        # Determine which case is active and update accordingly
        if self.radio_box:
            selected_case = self.radio_box.get_selected_case()
            
            if selected_case == '1':
                self.ids.valnow.text = rounded_value
                #self.active_label = 'valnow'
            elif selected_case == '2':
                self.ids.locked1.text = rounded_value
                #self.active_label = 'locked1'
            elif selected_case == '3':
                self.ids.locked2.text = rounded_value
               # self.active_label = 'locked2'
        else:
            # Default behavior if no radio box is connected
            self.ids.valnow.text = rounded_value
    
        
        
        
    def all_vals(self):
        self.locked_vals = [float(self.ids.valnow.text), float(self.ids.locked1.text), float(self.ids.locked2.text)]
        return self.locked_vals
    
class number_input_format(BoxLayout):
    def __init__(self, namee='Value', min_val=0, max_val=100, default=50, step=1, **kwargs):
        super().__init__(**kwargs)
        
        self.namee = namee
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        
        # Set parameter-dependent properties after .kv has created the widgets
        self.ids.name_label.text = namee + ':'
        self.ids.text_input.text = str(default)

class WarningBox(BoxLayout):
    def __init__(self, warning_text, **kwargs):
        super().__init__(**kwargs)
        self.ids.warning_label.text = warning_text



class InputUnit(BoxLayout):
    def __init__(self, use_radio_box=False, **kwargs):
        super().__init__(**kwargs)
        self.entry_widgets = []
        
        self.inputSlider = SimpleSlider()
        self.add_widget(self.inputSlider)
        self.options = RadioBoxFormat()
        
        # Setup widgets (to be overridden by subclasses)
        self._setup_widgets()
        
        # Add entry widgets to layout
        print(f"About to add widgets. entry_widgets = {self.entry_widgets}")
        for widget in self.entry_widgets:
            print(f"Adding widget: {type(widget)} - {widget}")
            self.add_widget(widget)

        # Create button layout
        self.buttons = self._create_button_layout(use_radio_box)
        self.add_widget(self.buttons)
        
        # Calculate minimum height after all widgets are added
        # self.bind(minimum_height=self.update_height)

        # self.buttons = BoxLayout(orientation = "horizontal", size_hint_y = None, height = 50)
        
        # # self.lock1, self.lock2 = LockBox(), LockBox()
        # # self.buttons.add_widget(self.lock1)
        # # self.buttons.add_widget(self.lock2)
        
        # self.buttons.add_widget(self.options)
        
        # self.compute = ComputeButton()
        # self.compute.bind(on_press=self.on_compute_button)
        # self.buttons.add_widget(self.compute)
        
        
        # self.add_widget(self.buttons)
        
        # # Calculate minimum height after all widgets are added
        self.bind(minimum_height=self.update_height)
    
    def _create_button_layout(self, use_radio_box):
        """Create the button layout with optional radio box"""
        buttons = BoxLayout(orientation="horizontal", size_hint_y=None, height=50)
        
        self.compute = ComputeButton()
        
        # Add radio box if specified
        if use_radio_box and self.options:
            buttons.add_widget(self.options)
            self.space = Label()
            buttons.add_widget(self.space)
            self.options.size_hint_x = 0.3
            self.space.size_hint_x = 0.05
            self.compute.size_hint_x = 0.65
            
        
        # Add compute button
        
        
        self.compute.bind(on_press=self.on_compute_button)
        buttons.add_widget(self.compute)
        
        return buttons
    
    def update_height(self, *args):
        """Update the height to match minimum_height"""
        self.height = self.minimum_height
    
    def _setup_widgets(self):
        """Override this in subclasses to define entry_widgets"""
        pass
    
    def on_compute_button(self, instance):
        """Override this in subclasses"""
        pass
    

    
    def dataToPlot(self): # gets replaced in subclasses 
        self.c1 = self.inputSlider.ids.inslider.value
        
        self.x_values = np.logspace(-10, 3, 1000)  # 1000 points for smooth curve
        # Calculate log(x) values
        y_values = self.c1 * np.log10(self.x_values)
        
        return (y_values)
    
    def create_plots(self):
        """Create the initial matplotlib plot"""
        self.graphTab=BoxLayout(orientation='vertical', size_hint=(1, 0.1))
        y_values = self.dataToPlot()
        # Create the plot
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        # Plot the main curve
        self.ax.plot(self.x_values, y_values, 'b-', linewidth=2, label='log₁₀(x)')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('y')
        
        plt.tight_layout()
        
        # Create canvas and add to widget
        self.canvas_widget = FigureCanvasKivyAgg(self.fig)
        #self.add_widget(self.canvas_widget)
        
        return self.canvas_widget
        
    def update_plots(self, instance=None):
        
        y_values = self.dataToPlot()
        
        # Clear and redraw
        self.ax.clear()
        self.ax.plot(self.x_values, y_values, 'b-', linewidth=2, label='log₁₀(x)')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('y')
        
        # Redraw the canvas
        self.canvas_widget.draw()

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
        
        self.figpnt,self.axespnt=plt.subplots(nrows=1,ncols=2,figsize=(12,5))
        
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
        
        # for i in range(self.inputraw_lstm.shape[0]):
            # self.pntpltT=self.axespnt[0].plot(self.inputtime, self.mdptT[i]-273.15, 
                                # color=colors[i], marker=markers[i], markersize=3, 
                                # label=labels[i], linestyle='none')
            # self.pntpltcl=self.axespnt[1].plot(self.inputtime, self.mdptcl[i], 
                                # color=colors[i], marker=markers[i], markersize=3, 
                                # label=labels[i], linestyle='none')

        # self.axespnt[0].set_xlabel(r'Time (hr)')
        # self.axespnt[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        # self.axespnt[0].set_title('Mid point temperature vs time')
        # self.axespnt[1].set_xlabel(r'Time (hr)')
        # self.axespnt[1].set_ylabel(r'Moisture concentration $\left(\frac{mol}{m^3}\right)$')
        # self.axespnt[1].set_title('Mid point water concentration vs time')
        # self.axespnt[0].legend()
        # self.axespnt[1].legend()

        
        
        
        
        
        # self.pntpltT=self.axespnt[0].plot(self.inputtime, self.mdptT-273.15,'r^',markersize=3,label='Ensemble')

        # self.pntpltcl=self.axespnt[1].plot(self.inputtime,self.mdptcl,'r^',markersize=3,label='Ensemble')

        self.axespnt[0].set_xlabel(r'Time (hr)')
        self.axespnt[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        self.axespnt[0].set_title('Mid point temperature vs time')
        self.axespnt[1].set_xlabel(r'Time (hr)')
        self.axespnt[1].set_ylabel(r'Moisture concentration $\left(\frac{mol}{m^3}\right)$')
        self.axespnt[1].set_title('Mid point water concentration vs time')
        self.axespnt[0].legend()
        self.axespnt[1].legend()

        
        plt.tight_layout()
        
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

        
        # self.transmulthTtil_padded_avg = self.transmulthTtil_padded_avg.reshape(1221)
        # self.transmulthMtil_padded_avg = self.transmulthMtil_padded_avg.reshape(1221)
        
        self.graphTab=BoxLayout(orientation='vertical', size_hint=(1, 0.1))
        
        
        
        self.figavplt,self.axesav=plt.subplots(nrows=1,ncols=2,figsize=(12,5))
        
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
        
        plt.tight_layout()
        
        # Create canvas and add to widget
        self.avg_plots_widget = FigureCanvasKivyAgg(self.figavplt)
        #self.add_widget(self.canvas_widget)
        return self.avg_plots_widget
    
    def contour_plot(self, plot_type='T', tstind=730, clr="plasma"):
        """
        Create contour plots for temperature or concentration
        
        Args:
            plot_type: 'T' for temperature or 'cl' for concentration
        """
      
        
        fig_attr = 'figcon' + plot_type
        ax_attr = 'axcon' + plot_type
        widget_attr = 'cont' + plot_type + '_widget'
        con_attr = 'con' + plot_type
        dispcon_attr = 'dispcon' + plot_type
        cbar_attr = 'cbar' + plot_type
        
        # Determine which data and widgets to use
        if plot_type == 'T':
            data = self.transmulthTtil_padded_dec
            offset = -273.15  # Convert K to C for temperature
            
        elif plot_type == 'cl':
            data = self.transmulthcltil_padded_dec  # or whatever your cl data is called
            offset = 0  # No conversion needed
            # fig_attr = 'figconcl'
            # ax_attr = 'axconcl'
            # widget_attr = 'contcl_widget'
            # con_attr = 'concl'
            # dispcon_attr = 'dispconcl'
            # cbar_attr = 'cbarcl'
        else:
            raise ValueError(f"Unknown plot_type: {plot_type}")
        
        # Clear or create figure
        if hasattr(self, fig_attr) and getattr(self, fig_attr) is not None:
            getattr(self, fig_attr).clear()
        else:
            setattr(self, fig_attr, plt.figure(figsize=(16, 2)))
        
        fig = getattr(self, fig_attr)
        
        # Create GridSpec: 2 plots + colorbar space
        gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.05], wspace=0.3)
        ax = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
        setattr(self, ax_attr, ax)
        cbar_ax = fig.add_subplot(gs[2])
        
        valspind = 0
        #self.tstind = 1200
        
        # setting the colors
        vmin, vmax = np.min(data[valspind][tstind] + offset), np.max(data[valspind][tstind] + offset)
        levels = np.linspace(vmin, vmax, 21)
        
        con = ax[0].contourf(self.meshplotx[valspind]*100, 
                             self.meshploty[valspind]*100, 
                             data[valspind][tstind] + offset, 
                             cmap=clr, levels=levels)
        setattr(self, con_attr, con)
        
        dispcon = ax[1].contourf(self.meshplotx[valspind]*100 + self.u1_result[valspind][tstind]*100,
                                 self.meshploty[valspind]*100 + self.u2_result[valspind][tstind]*100,
                                 data[valspind][tstind] + offset,
                                 cmap=clr, levels=levels)
        setattr(self, dispcon_attr, dispcon)
        
        # Match axes limits
        xlim = ax[0].get_xlim()
        ylim = ax[0].get_ylim()
        ax[1].set_xlim(xlim)
        ax[1].set_ylim(ylim)
        
        # Optional: ensure equal aspect ratio on both
        ax[0].set_aspect('equal')
        ax[1].set_aspect('equal')
        
        #ax[0].set_xlabel(r'Time(hr)')
        #self.axesav[0].set_ylabel(r'Temperature $\left(^oC\right)$')
        ax[0].set_title(f"{plot_type} map without deformation")
        ax[1].set_title(f"{plot_type} map with deformation")
        
        
        cbar = fig.colorbar(dispcon, cax=cbar_ax)
        setattr(self, cbar_attr, cbar)
        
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
        
        # self.avpltT[0].set_data(self.inputtime,self.transmulthTtil_padded_avg-273)
        # self.avpltcl[0].set_data(self.inputtime,self.transmulthMtil_padded_avg)
        
        # Avg plots

        # Update all midpoint plots
        for i in range(len(self.pntpltT)):
            self.pntpltT[i].set_data(self.inputtime/3600, self.transmulthTtil_padded_dec[i,:,14, 0]-273)
            self.pntpltcl[i].set_data(self.inputtime/3600, self.transmulthcltil_padded_dec[i,:,14, 0])
    
            self.avpltT[i].set_data(self.inputtime/3600,self.transmulthTtil_padded_avg[i])
            self.avpltcl[i].set_data(self.inputtime/3600,self.transmulthMtil_padded_avg[i])
    
    
    
        # self.pntpltT[0].set_data(self.inputtime,self.transmulthTtil_padded_dec[0,:,14, 0]-273)
        # self.pntpltcl[0].set_data(self.inputtime,self.transmulthcltil_padded_dec[0,:,14, 0])
                       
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

    
class BactUnit(InputUnit):        
 
    def _setup_widgets(self):
        # All widgets now have explicit heights set in .kv file
        self.remove_widget(self.inputSlider)
        self.D_ref = SimpleSlider('D_ref (min)', 0.01, 10.0, 0.06, 0.01)        
        self.T_ref = SimpleSlider(r'T_ref (C)', 50, 127, 80, 1)
        self.RH_ref = SimpleSlider('RH_ref (%)', 25, 100, 70, 5)       
        self.z_T = SimpleSlider('z_T (C)', 0.30, 20, 12.62, 0.02)
        self.z_RH = SimpleSlider('z_RH (%)', 5, 100, 22.6, 0.2)
        
        self.entry_widgets = [self.D_ref, self.T_ref, self.RH_ref, self.z_T, self.z_RH]
        
        self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        
        self.phys_unit = None
        self.params = [3.6, 80, 70, 12.62, 22.6]
        
    def get_aw(self): 
        self.Tdat_repack = self.phys_unit.transmulthTtil_padded_dec[:,:,14, 0] 
        self.cldat_repack = self.phys_unit.transmulthcltil_padded_dec[:,:,14, 0] 
        print("Tdat_repack: ", self.Tdat_repack)
        print("cldat_repack: ", self.cldat_repack)
        
        self.awdat_repack=1-np.exp(-3e-5*(self.Tdat_repack-228.75)*(self.cldat_repack*0.018/(0.12*1596)*100)**1.24)
        print("water activity: ", self.awdat_repack)
        
    
    def process_data(self):
        
        # inputraw=np.array([T,RH,hT,h,w])
        self.params = np.empty(5)
        for i in range(5):
            if isinstance(self.entry_widgets[i], SimpleSlider): 
                
                self.params[i] = self.entry_widgets[i].ids.inslider.value

                #print(widg.ids.inslider.value)
            elif isinstance(self.entry_widgets[i], number_input_format): 
                self.params[i] = float(self.entry_widgets[i].ids.text_input.text)

        self.params[0] += 273
        print(self.params)        
        
        # # Process bacterial inactivation parameters
        # # Order: D_ref, T_ref, RH_ref, z_T, z_RH
        # self.params = np.empty(5)
        
        # for i in range(5):
            # if isinstance(self.entry_widgets[i], slider_format): 
                # self.params[i] = self.entry_widgets[i].all_vals()[2]
                # print(self.entry_widgets[i].all_vals())
            # elif isinstance(self.entry_widgets[i], number_input_format): 
                # self.params[i] = float(self.entry_widgets[i].ids.text_input.text)
        
        # # Convert T_ref from Celsius to Kelvin (index 1)
        # self.params[1] += 273.15
        
        # print(f"Bacterial params: D_ref={self.params[0]}, T_ref={self.params[1]}K, RH_ref={self.params[2]}, z_T={self.params[3]}, z_RH={self.params[4]}")
        
        return self.params
    
    def bigelow_data(self):
        # Use parameters from sliders
        Dref = self.params[0] * 60  # Convert D_ref from minutes to seconds
        Tref = self.params[1] #- 273.15  # Convert from Kelvin back to Celsius for calculation
        Zref = self.params[2]  # RH_ref (%)
        Z_T = self.params[3]  # z_T (C)
        Z_RH = self.params[4]  # z_RH (%)

        case = 0
        self.y_deactivation = 10**((self.Tdat_repack[case] - 273.15 - Tref) / Z_T * (self.awdat_repack[case] * 100 - Zref) / Z_RH)
        
        self.log_red_0 = scipy.integrate.cumulative_trapezoid(
            self.y_deactivation, 
            self.inputtime[:, 0], 
            axis=0, 
            initial=0
        ) / Dref
        
        print("y_deactivation: ", self.y_deactivation)
        print("log_red_0: ", self.log_red_0)
    
    # def bigelow_data(self):
        # Tref,Zref,Dref=70,80,0.6*60
        # Z_T,Z_RH=12.62,22.6

        # case=0
        # self.y_deactivation=10**((self.Tdat_repack[case]-Tref-273.15)/Z_T*(self.awdat_repack[case]*100-Zref)/Z_RH)
        
        # self.log_red_0=scipy.integrate.cumulative_trapezoid(self.y_deactivation,self.inputtime[:,0],axis=0,initial=0)/Dref
        
        
    
    def arrhenius_data(self):
        k_0=3.31e48/60
        Ea=311.9e3
        beta=7.3
        awref=0.8
        
        case =0
        self.k_arr=k_0*np.exp(Ea/8.314/self.Tdat_repack[case])*beta*(self.awdat_repack[case]-awref)
        self.log_red_arr=1/np.log(10)*scipy.integrate.cumulative_trapezoid(self.k_arr,self.inputtime[:,0],axis=0,initial=0) # to be plotted the same way as mdpt temp
        
        print("log_red_arr: ", self.log_red_arr)
        
    def predrawn_plots(self):
        
        print("=== Starting predrawn_plots ===")
    
        self.bigelow_data()
        print("bigelow_data completed")
        
        self.arrhenius_data()
        print("arrhenius_data completed")
        
        self.figpnt, self.axespnt = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))
        print(f"Figure created: {self.figpnt}")
        print(f"Axes created: {self.axespnt}")

        
        colors = ['r', 'b', 'g']
        markers = ['^', 'o', 's']
        labels = ['Case 1', 'Case 2', 'Case 3']
        
        # Initialize lists to store all plot objects
        self.pntpltbl = []
        self.pntpltar = []
        
        # for i in range(self.inputraw_lstm.shape[0]):
        for i in range(1):
            
            print(f"Plotting data for case {i}")
            print(f"inputtime shape: {self.inputtime.shape}")
            print(f"log_red_0 shape: {self.log_red_0.shape}")
            print(f"log_red_arr shape: {self.log_red_arr.shape}")
            # plot() returns a list, so we append the first element [0]
            self.blpnt = self.axespnt[0].plot(self.inputtime/3600, self.log_red_0, 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            self.arpnt = self.axespnt[1].plot(self.inputtime/3600, self.log_red_arr,
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            
            self.pntpltbl.append(self.blpnt[0])  # Append the Line2D object
            self.pntpltar.append(self.arpnt[0])
    
    
        self.axespnt[0].set_title('Bigelow Model')
        self.axespnt[1].set_title('Arrhenius Model')
    
    
        plt.tight_layout()
        
        # Create canvas and add to widget
        self.midpoint_plots_widget = FigureCanvasKivyAgg(self.figpnt)
        #self.add_widget(self.canvas_widget)
        
        print(f"Canvas created: {self.midpoint_plots_widget}")
        print(f"Canvas size: {self.midpoint_plots_widget.size}")
        
        return self.midpoint_plots_widget
    
    
    def update_plots(self, instance=None):
        
        for i in range(len(self.pntpltbl)):
            self.pntpltbl[i].set_data(self.inputtime/3600, self.log_red_0)
            self.pntpltar[i].set_data(self.inputtime/3600, self.log_red_arr)
    
            # self.avpltT[i].set_data(self.inputtime,self.transmulthTtil_padded_avg[i])
            # self.avpltcl[i].set_data(self.inputtime,self.transmulthMtil_padded_avg[i])
    
    
    
        # self.pntpltT[0].set_data(self.inputtime,self.transmulthTtil_padded_dec[0,:,14, 0]-273)
        # self.pntpltcl[0].set_data(self.inputtime,self.transmulthcltil_padded_dec[0,:,14, 0])
                       
        # Recalculate limits and update views for all axes
        for ax in [self.axespnt[0], self.axespnt[1]]:
            ax.relim()
            ax.autoscale_view()
        
        # Single draw call for the entire figure
        #self.avg_plots_widget.draw()
        self.midpoint_plots_widget.draw()
        
   
        # Avg plots

        # self.avpltT[0].set_data(self.inputtime,self.transmulthTtil_padded_avg)
        # self.avpltcl[0].set_data(self.inputtime,self.transmulthMtil_padded_avg)
                       
        # # Recalculate limits and update views for all axes
        # for ax in [self.axesav[0], self.axesav[1], self.axespnt[0], self.axespnt[1]]:
            # ax.relim()
            # ax.autoscale_view()
        
        # # Single draw call for the entire figure
        # self.avg_plots_widget.draw_idle()
        
        # # Contour plots 
        
        # self.T_contour_data(730)
        # self.cl_contour_data(730) # change to use factor of *0.018/(0.12*1596)
        
        x=1
    
    def on_compute_button(self, instance):
        #global runnable = false 
        #self.compute.is_loading = True
        
        # self.predict_T_cl() #updates the prediction results
        # self.avg_data() #updates the data that needs to be plotted
        
        
        # self.update_plots(instance)
        self.process_data()
        self.get_aw()
        self.bigelow_data()
        self.arrhenius_data()
                
        self.update_plots(instance)
     
class ScalableLeftSide(ScrollView):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.warnings = []  # Track active warnings
        self.compute_button = None  # Reference to compute button
        
    
    def show_warning(self, entry_widget, warning_text):
        """Show warning next to an entry widget and disable compute"""
        warning = WarningBox(warning_text)
        self.warnings.append(warning)
        
        # Add warning after the entry widget
        parent = entry_widget.parent
        index = parent.children.index(entry_widget)
        parent.add_widget(warning, index)
        
        # Make compute button unclickable (grayed out)
        if self.compute_button:
            self.compute_button.disabled = True
    
    def clear_warning(self, warning):
        """Remove a warning and re-enable compute if no warnings remain"""
        if warning in self.warnings:
            warning.parent.remove_widget(warning)
            self.warnings.remove(warning)
        
        # Re-enable compute if no warnings left
        if not self.warnings and self.compute_button:
            self.compute_button.disabled = False
    

class GraphTab(TabbedPanelItem):
    def __init__(self, name=None, **kwargs):

        super().__init__(**kwargs)
    
    def add_graphs(self, graph):
        """Call this method to add a graph after construction"""
        print(f"=== add_graphs called ===")
        print(f"Graph widget: {graph}")
        print(f"Graph type: {type(graph)}")
        print(f"graph_container: {self.ids.graph_container}")
        
        #graph.size_hint = (1, 1)
        graph.size_hint = (1, None) 
        graph.height = 500  
        self.ids.graph_container.add_widget(graph)
        
        print(f"Children in graph_container: {self.ids.graph_container.children}")
        print(f"Number of children: {len(self.ids.graph_container.children)}")
       
class PhysTab(GraphTab): # instantiated automatically when RightSide is created
    def __init__(self, name=None, **kwargs):

        super().__init__(**kwargs)
        
        self.timestamp = SimpleSlider("Time (s)", 0, 36000, self.to_tmstp(730), 600) #
        
        
        self.physUnit = None
    
    def to_tstind(self,tmstp): 
        tstind = tmstp if tmstp in range(0,201) else (200+(tmstp-200)/5 if tmstp<2010 else (200+361+(tmstp-2020)/20 if tmstp<10050 else 200+361+400+(tmstp-10100)/100   ))
        tstind = int(round(tstind, 0))
        return tstind 
        
    def to_tmstp(self,tstind): 
        inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        return int(inputtime[tstind,0])
    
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


class RightSide(TabbedPanel):
    pass    
    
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
    Config.set('kivy', 'log_level', 'info')
    
    # apply all these changes
    Config.write()

    DryingGuiApp().run()
    