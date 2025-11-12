# Drying App GUI
This is the GUI for a tensorflow-based surrogate model of temperature and moisture during the convective drying of fruit, as well as resulting bacterial safety predictions. 

To run, run from DryingAppGUI. It is dependent on genericBigelow for bacterial kinetics and loadwclasses for the tensorflow model. 

I will also upload my LaTeX files here once we move on to the manuscript. 


fix spacing issue on doubled graphs
make sure time is in hours
visibly thick lines instead of points
put labels + title on contours


screenshot of the whole things
screenshot of the entire plots for physics

hardcode -> comparisons: 
- 

separate screenshot of input widgets
multiple times for the contours


# BULLET POINTS ABOUT DESIGN CHOICES:
- Uses python
	 - Kivy for GUI
	 - both matplotlib and matplotlib.pyplot for plots
	 - numpy for a good deal of the numerical calculations
- We chose Kivy bc we were originally going to do this on a phone	
	- Between Kivy, Beeware and Flet, Kivy had better matplotlib support than Beeware or Flet, and even though Flet would have made for a more cross-platform and web-native app, it would have significantly added to the size of the phone .apk files
- Design choices: 
	- It was pretty important to me that all user-inputted parameters be on the same page, so that the user can easily see all of the information that the app expects
	- We used sliders rather than text boxes to (at least temporarily) avoid having to do data validation
	- The graphs are on separate tabs for readability and clarity as to what they're looking at
	- Graphs and input parameters are visible simultaneously so that the user can most easily see changes as they modify parameters
	- There are multiple compute buttons so that the user is not attempting to compute/graph data related to inputs they haven't yet modified
- In terms of functionality: 
	- each computational module and the widgets for its input paramters are handled separately - physics is separate from bacterial kinetics and quality
	- Once the physics unit is computed, the user may compute/graph the other units
	- Each computational unit instantiates and modifies the graphs on the right side of the app. 
		- As a result, in order for all elements to be present on startup, predictions are done and graphs are made with the default values as the program is started. 
	- The tensorflow model, and all other app resources, are loaded once on startup. A prediction is done based on the current values of the sliders, as well as any saved values appearing as labels, when the user clicks compute
		- To avoid having the user repeatedly click the compute button once a computation has started (particularly on slow computers), the compute button is disabled for the duration of the computation
		- On my computer (Thinkpad P16s Gen 2 with AMD), startup takes around 6-7s and each prediction takes 1-2 seconds
	- matplotlib.pyplot graphs are lazily reloaded to the extent possible - the canvas widget with the graph only redraws the absolute minimum that needs to be redrawn
	- matplotlib graphs (right now, only the contour plots and their temperature/cl bars) are entirely cleared and redrawn every time that compute is clicked
	- The contour graphs are equipped with a (Kivy) slider for the timestamp that the graph is displaying. Changes in this do not fully reload the contour graphs
- Data processing (for each set of inputs): 
	- a 1221 by 3 array is made of the timestamps, the sine of the timestamps, and the square of the sine of the timestamps. 
	- a 1221 by 5 array is made by repeating the values of the user's input 
	- these are combined to make a 1221 by 8 array
	- (... please elaborate more here)
	- predictions come out in the form of a 1 x 1221 x 30 x 60 array (where 1 is the number of input sets being calculated at a time - up to three can be done at the same time)
	- midpoint value is plotted just as that particular row of the array
	- average values are calculated by np.simpson integrating over the entire spatial area
	



# TO DO: 

## Graphs 
### Phys Graphs
- [x] ~~Added contour plot~~
- [x] ~~Added slider to contour plot~~
	- [x] ~~fixed directly ensuing bugs~~
	
### by 11/7 (higher priority than below)
- [x] fix midpoint graph to use data from model
- [x] fix color scheme issue
- [ ] rescale cl contours to be the same unit as non-contour

## To add comparison capabilities: 

### by 11/7: 

#### make gui elements for comparison plots
- [x]  separate textboxes for numbers + for their labels on the sliders	
	- [x] make the numbers larger and more visible
- [x] make lock buttons 
#### add a second set of numbers as parameters for everything
- [x] make slider_format report the addtnl nums
- [ ] refactor PhysUnit.process_data() to use a 2d array
	- [ ] fix all uses of PhysUnit.params to be just the first vector
- [ ] plot all three vectors
	- [ ] midpoint plots
	- [ ] avg_data, avg_plots
		- [ ] make legend
		- [ ] configure legend
- [ ] replace the lock buttons with a radio_box_format togglebutton set
	- [ ] get it to print which one is down
	- [ ] give each slider_format a self.which (which button is down)
	- [ ] fix the slider binding to use this	
		- [ ] and also to change the color when it's doing that
	- [ ] refactor physUnit.process_data to use the label texts instead of the slider value
#### make it so that the comparison isn't there by default
at this point the slider_format would have a function bound to the (parametrically given result of the) radio_box_format, that directly modifies the labels
- [ ] give radio_box_format a python defined class
	- [ ] put it in an empty gui
	- [ ] modify it s.t. the first button reads, save value and the other two aren't visible
		- [ ] if clicked, -> all three buttons appear. first one is still, save value, and the second ones are, case A and case B 
		- [ ] if clicked again, becomes case C
- [ ] link it to slider_format

		



### by  11/10 - hard deadline
3. re-write the graphing functions to take an arbitrary number of parameters (while still running them w one)
4. save the results of multiple tensorflow model runs
	1. figure out how to do this
5. graph multiple things on the same graph
	1. (deal w avg first, then midpt)
	
	
write up bullet points on 
- descriptoin of tools use
- go into design choices of UI
- talk abt what is done to user input to get to the result 
	- changes in shape, etc. 
	- normalizaiton
	- how the tensorflow model works - is it cached? not? does it get loaded every time? 
	- what is done after predictions
give information needed to make a narrative
get in by sunday morning

prioritize getting in the info first
	

## Readability issues
- [ ] enlarge size of text on PhysTab
- [ ] deal with the fact that the titles for the midpoint graphs overlap when window is too small
- [ ] change RH and D_ref to be sliders
- [ ] add axis labels and titles to contour graphs + their colorbars
- [ ] change from seconds to hours for midpt and avg graphs
- [ ] prevent the title from running off the page
- [ ] fix spacing issue between the graphs 
 [ ] deal w the colorbars moving around as you chang ethe timestamp

## Aesthetic issues/longer term GUI issues
- [ ] color code the different units (phys vs bact vs qual)
- [ ] enable the user to minimize the input section and see only the graphs

## Needs to be addressed before moving onto mobile: 
- [x] ~~located USB-A to USB-C cable~~
- [x] ~~successfully installed the app~~
- [ ] deal with NDK situation
- [ ] compile again 
- [ ] make sure all components are present
	- [ ] may need to temporarily fork and hardcode the size of some things
	- [ ] enable dynamic sizing (so that it's the correct size on both phone and computer
	

## Bacterial kinetics
- [ ] make dropdown menu for model, and for which bacterial

