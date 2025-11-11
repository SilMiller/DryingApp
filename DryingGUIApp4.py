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

class WrappingLabel(Label):
    pass
class ScalableLeftSide(BoxLayout):
    pass

from genericBigelow0 import bactComputation
from kivy.lang import Builder
# Load a specific .kv file
Builder.load_file("GUIstyles2.kv")


    
class slider_format(BoxLayout):
    def __init__(self, namee='Value', left=0, right=9, default=5, increment=0.1):
        super().__init__(orientation='horizontal', size_hint=(1, 0.1))
        self.namee = namee 
        # Min value label
        min_label = Label(
            text=str(left),
            size_hint=(0.1, 1),
            font_size='16sp',
        )
              
        
        # Create a slider (0 to 9)
        self.slider = Slider(
            min=left,
            max=right,
            value=default,
            step=increment,
            size_hint=(0.7, 1)
        )
        self.slider.bind(value=self.on_slider_change)
        
        # Max value label
        max_label = Label(
            text=str(right),
            size_hint=(0.1, 1),
            font_size='16sp'
        )
        
        # Current value label (positioned above slider)
        self.value_label = WrappingLabel(
            text= namee+': 5',
            size_hint=(0.1, 1),
            font_size='16sp'
        )
        
        # Add components to slider layout
        self.add_widget(self.value_label)
        self.add_widget(min_label)
        self.add_widget(self.slider)
        self.add_widget(max_label)
        
        
    def on_slider_change(self, instance, value):
        self.value_label.text = self.namee + ': ' + str(round(float(self.slider.value), 1))

class number_input_format(BoxLayout):
    def __init__(self, namee='Value', min_val=0, max_val=100, default=50, step=1):
        super().__init__(orientation='horizontal', size_hint=(1, 0.1))
        self.namee = namee
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        
        # Label for the input name
        self.name_label = Label(
            text=namee + ':',
            size_hint=(0.6, 1),
            font_size='16sp',
            halign='left',
            valign='middle'
        )
        self.name_label.bind(size=self.name_label.setter('text_size'))
        
        # Text input for value
        self.text_input = TextInput(
            text=str(default),
            multiline=False,
            size_hint=(0.4, 1),
            font_size='16sp',
            input_filter='float'
        )
        
        # Add components
        self.add_widget(self.name_label)
        self.add_widget(self.text_input)


class InputUnit(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.entry_widgets = {}
        
        self.inputSlider = slider_format()
        self.add_widget(self.inputSlider)
        
        # Setup widgets (to be overridden by subclasses)
        self._setup_widgets()
        
        # Add entry widgets to layout
        for widget in self.entry_widgets.values():
            self.add_widget(widget)
        
        # Compute button
        self.compute = Button(
            text='compute!',
            font_size='20sp',
            size_hint=(1, 0.3)
        )
        self.compute.bind(on_press=self.on_compute_button)
        self.add_widget(self.compute)
    
    def _setup_widgets(self):
        """Override this in subclasses to define entry_widgets"""
        pass
    
    def on_compute_button(self, instance):
        """Override this in subclasses"""
        pass
    
    def dataToPlot(self):
        self.c1 = self.inputSlider.slider.value
        
        self.x_values = np.logspace(-10, 3, 1000)  # 1000 points for smooth curve
        # Calculate log(x) values
        y_values = self.c1 * np.log10(self.x_values)
        
        return (y_values)
    
    def create_plot(self):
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
        
    def update_plot(self, instance=None):
        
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
        # df = bactComputation()
    def _setup_widgets(self):
        self.entry_widgets = {
            'pres': slider_format(r'Gauge pressure (bar)', -0.9, 0.9, 0.0, 0.05),
            'Ti': slider_format('Initial temperature (C)', 7, 47, 27, 1),
            'Tb': slider_format(r'Drying temperature (C)', 37, 127, 82, 1),
            'Xo': number_input_format('Initial moisture content (db)', 2.0, 5.0, 3.5, 0.1),
            'rh': number_input_format('RH (%)', 0.0, 10.0, 1.0, 0.1),
            'ht': slider_format('Heat transfer coeff (W/m^2K)', 25, 75, 40, 1),
            'por': number_input_format('Porosity', 0.75, 0.95, 0.88, 0.01),
            'kp': number_input_format('Thermal conductivity', 0.1, 0.8, 0.2, 0.05),
            'cp': number_input_format('Specific heat (J/kg K)', 750, 2500, 1650, 50),
            'rhop': number_input_format('Density', 800, 2000, 1650, 10)
        }
    
    
    def on_compute_button(self, instance):
        # Your computation logic here
        self.update_plot(instance)
    
    
 

 
 
class graphTab(TabbedPanelItem):
    def __init__(self, graph, name=None):
        super().__init__(text='Tab 1')
        
        # Create a BoxLayout to contain the widgets
        layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        # Add label with size_hint to prevent it from taking too much space
        label = Label(text='Graph: ', size_hint_y=None, height=30)
        layout.add_widget(label)
        
        # Add graph with size_hint to make it fill remaining space
        graph.size_hint = (1, 1)
        layout.add_widget(graph)
        
        # Add the layout to the tab
        self.add_widget(layout)
       
    
class DryingGuiApp(ky.App):       
    def build(self):
        # layout = Builder.load_file("dryinggui.kv")
        
        # Create the main layout
        input_layout = BoxLayout(orientation='vertical', padding=20, spacing=20)
        
        # Create a label with "Hello World" text
        
        left = ScalableLeftSide()
        phys = left.ids.entry
        graph1 = phys.create_plot()

        
        
        # Add widgets to the layout
        # input_layout.add_widget(descr)          
        input_layout.add_widget(left)
        #input_layout.add_widget(entry)
       
        
        tabs = TabbedPanel()
        # Create first tab
        tab1 = graphTab(graph1)
       
        tab2 = TabbedPanelItem(text='Tab 2')
        tab2.add_widget(Label(text='Content for Tab 2'))
        
        # Add tabs to the panel
        tabs.add_widget(tab1)
        tabs.add_widget(tab2)
        
        layout = BoxLayout(orientation='horizontal', padding=20, spacing=20)
        layout.add_widget(input_layout)
        layout.add_widget(tabs)
        
        # Builder.load_file("GUIstyles3.kv")
        
        # print("Building app...")
        # # Explicitly load the file
        # root = Builder.load_file('GUIstyles3.kv')  # or whatever your file is named
        # print("Root widget:", root)
        # print("Root children:", root.children)

        
        return layout
        
    
        
    

    def on_text_change(self, instance, text):
        if text:
            self.hello_label.text = f"You typed: {text}"
        else:
            self.hello_label.text = "Text input is empty"
        
    
            

# Run the app
if __name__ == '__main__':
    DryingGuiApp().run()
    