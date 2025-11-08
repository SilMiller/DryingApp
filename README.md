# Drying App GUI
This is the GUI for a tensorflow-based surrogate model of temperature and moisture during the convective drying of fruit, as well as resulting bacterial safety predictions. 

To run, run from DryingAppGUI. It is dependent on genericBigelow for bacterial kinetics and loadwclasses for the tensorflow model. 

I will also upload my LaTeX files here once we move on to the manuscript. 

# TO DO: 

## Graphs 
### Phys Graphs
- [x] ~~Added contour plot~~
- [x] ~~Added slider to contour plot~~
	- [x] ~~fixed directly ensuing bugs~~
	
### by 11/7 (higher priority than below)
- [ ] fix midpoint graph to use data from model
- [ ] fix color scheme issue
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

