import kivy.app as ky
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
import numpy as np
from kivy.properties import BooleanProperty
from kivy.properties import StringProperty
import numpy as np
from numpy.random import default_rng

from safety import BactUnit
from gui3 import PhysUnit
from loadwclasses import NDStandardScaler, PhysModel
from components import WrappingLabel, ComputeButton, LockBox, RadioBoxFormat, SimpleSlider, slider_format, number_input_format, WarningBox, InputUnit, ScalableLeftSide, GraphTab, RightSide
from kivy.lang import Builder
# Load a specific .kv file
#Builder.load_file("rules17.kv")

class DryingGuiApp(ky.App):       
    def build(self):
               
        left = ScalableLeftSide()
        phys = left.ids.entry
        bact = left.ids.bact_entry
        # graph1 = phys.create_plots()

         
        tabs = RightSide()
        tabs.ids.physics.physUnit = phys
        
        phys.preload_files()
        phys.predict_T_cl()
        phys.predict_u1_u2()
        phys.avg_data()
        bact.phys_unit = phys
        
        bact.get_aw()
        
        layout = BoxLayout(orientation='horizontal', padding=20, spacing=20)
        layout.add_widget(left)
        layout.add_widget(tabs)

        return layout    
       
    

    
            

# Run the app
if __name__ == '__main__':
    DryingGuiApp().run()
    