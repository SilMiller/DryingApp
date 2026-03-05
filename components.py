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
import matplotlib as mpl
from matplotlib import gridspec
import matplotlib.patches as patches


from kivy.lang import Builder
# Load a specific .kv file
#Builder.load_file("component_rules.kv")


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
        self.ids.value_label.text = self.namee + ': ' + str(round(float(self.ids.inslider.value), 2))
    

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
                
            self.ids.inslider.value = float(getattr(self.ids, self.active_label).text)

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
    

class InputUnit(BoxLayout, InputComputations):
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
        
class RightSide(TabbedPanel):
    pass 
       

class ComponentTester(ky.App):       
    def build(self):
        inp = InputUnit()
               
        # left = ScalableLeftSide()
        # phys = left.ids.entry
        # graph1 = phys.create_plots()

         
        # tabs = RightSide()
        # tabs.ids.physics.physUnit = phys
        # tabs.ids.physics.add_graph(graph1)
        # now there's a timestamp slider
       
        # tabs.ids.physics.timestamp.bind(value=on_slider_change(tabs.ids.physics.get_tstind()))

        layout = BoxLayout(orientation='horizontal', padding=20, spacing=20)
        layout.add_widget(inp)
        # layout.add_widget(left)
        # layout.add_widget(tabs)

        return layout    
       
    

    
            

# Run the app
if __name__ == '__main__':
    ComponentTester().run()