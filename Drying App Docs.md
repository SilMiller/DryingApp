This document is intended to be documentation for the current state of the app, in greater detail than the milestones in the previous table. 
# Structure of the app
In general, the app has split front and back ends, with all prediction, computation, and graph rendering being done on the server using python, and all input processing and display being handled by the user's browser (client-side). 

As such, all code related to computation and rendering graphs (around 75% of the code, at the time) is the same as in the Kivy app from last semester. New programming was needed to separate the front and back ends: to send user input from people's browsers to the server and to send graphs from the server to the user's browser. 

As a result of my experience trying to deploy the Kivy version of the app, I chose to prioritize deployment this semester over the direct improvement of the app. While this came at the cost of adding some of the features Debmalya and I thought would most improve the user experience, dealing with deployment first made it much easier to find and address issues that only appeared on the server and likely saved me a lot of time. 

So far, the only major feature that has been added that wasn't in the Kivy version is being able to choose how many cases are run. However, by dint of using a pre-built web template, this app deals a lot better with changes in the width of the window, and I also added a spinner for while the computation is occurring. When the server is not overloaded, anecdotally, performance seems to be as good if not slightly better than the Kivy app. 
## Frameworks, languages and packages
The app uses: 
- **Python**, for computation and most logic: TensorFlow, NumPy, and Matplotlib
	- TensorFlow for prediction, with the model
	- NumPy for data processing and for computation of safety-related values
	- Matplotlib for rendering of graphs into .svg images
- **Flask**, which allows python and JS code to interact:
	- Allows python backend functions to be called from within JavaScript functions (for example, on a compute button)
	- Allows JavaScript to receive data (ex. images of graphs) from python functions
	- This app uses the `await fetch ...` pattern to do both of these, with decorators on the python functions to make them callable to JavaScript
- **JavaScript**, which connects the frontend (HTML) to the backend (Python, using Flask)
	- The JavaScript onCompute() is what is run when the compute button is clicked. It sends user input values to the python backend as parameters in python functions it calls, and then receives graphs as output, which it assigns to the HTML elements they are supposed to be in. 
	- JS detects when the timestamp slider has stopped changing, gets the value, renders a new contour plot, and displays it
	- Some purely frontend-related functionality is also handled by JS, including: 
		- Switching which case (eg. which HTML element) the slider is being used to control
		- Increasing and decreasing the number of cases
- **HTML**, which is the frontend. This is what the user interacts with, and also stores user inputs as properties of its elements. 
	- Most of these elements inherit from classes in the **MDB free web template**. This specifies their appearance and more importantly, how their appearance is supposed to differ between a computer, a tablet and a phone - MDB is specifically a web template for mobile devices. 
- **Gunicorn**, which handles multiple simultaneous requests from different people's browsers to the python backend, using 'workers' that are assigned processes. 
- **Nginx**, which forwards the users' requests to the server in a way that allows multiple instances of app (ie. multiple people having the app website open) to be able to run simultaneously
- **systemd**, which allows the app to run as a daemon (background program) on the server, and to be the program that the IP address is bound to. 
## Structure of my code
I currently have four important files that I work with directly: 
### loadwclasses.py
This is python code which handles the initial loading of the models and prediction. Almost all of this is Debmalya's code. My only additions were to wrap it in a class, PhysModel. 
### computations_graphs.py
This is almost all of my python code. It contains three important classes, as well as the main compute() function. 
#### InputComputations
This is a generic class that can make scatterplots or contour plots with all of the labels, titles, etc. that they are supposed to have. This is inherited into other functions. 

#### PhysComputations
This inherits from InputComputations. It contains code for all of the code for pre-loading the models, predicting using the models and user input, and rendering all of the physics-related graphs. All direct results from prediction are properties of the instance of this class. 
#### BactComputations
This also inherits from InputComputations. It contains code to compute bacterial safety parameters and graph results based on the results of the physics unit, which it accesses by having the PhysComputations instance as a property. 
#### compute()
This calls all of the relevant prediction, computation and graphing functions from other classes. 

### glue.js
This is the static JS file with the JS compute function, the JS function to update contour plots, and JS functions for the buttons selecting the number of cases and selecting a case. 

### basic-gui.html
This is the front end. It primarily specifies the layout of the web page - almost everything graphic design-related is already defined for the MDB classes that elements inherit from. It also specifies the IDs of elements, which are used when referring to them in the JavaScript functions. 

## File tree
The following shows the location of these four files. Other files for the model, for the MDB template, or which should be removed from the repo, are not shown. 

```
repo/
├── computations_graphs.py
├── loadwclasses.py
├── templates/
|   └── basic-gui.html
├── static/
│   ├── js/
|	│   └── glue.js
│   └── css/
├── encoders/
├── decoders/
├── normalizers/
└── scalers/
```
# Example traceback
The way the components of this app interact can be illustrated by what happens between opening the app's web page and viewing graphed results: 
1. You type in the IP address, http://178.156.195.184/
2. Nginx forwards this request to the server
3. This connects to the server. 
	1. Specifically, because of the systemd daemon, this connects to an app called dryingapp, which is our app. 
4. One of the gunicorn workers starts the python program on the server
	1. The python program creates an instance of PhysComputations, called phys
	2. phys loads the models by creating an instance of PhysModel, which, during instantiation, sets up all necessary components of the models. 
	3. An instance of BactComputations is created, called bact
	4. The physUnit property of bact is set to be phys
5. At the same time that models are loaded, a web page will appear
	1. What you are seeing is the HTML frontend
	2. The appearance of most elements will be specified by their parent MDB classes, which is what the web template is. 
	3. The behavior of some elements will also be specified in pre-written MDB JS code
	4. The MDB web template, as well as my JS code, will have been loaded into your browser
6. You click the increase button to do 2 cases instead of 1
	1. The plus button triggers a JS function which changes the number on display for the number of cases
7. You click on the other case in the radio button below the case values
	1. This triggers a JS function that connects the slider values with that case, rather than the first case
8. You manipulate a slider to change the parameters for a case
	1. HTML displays the slider value next to the slider and in the values for that case
9. You click compute
	1. This triggers the onCompute() JS function:
		1. The spinner starts spinning, representing that it is loading
		2. onCompute() gets the number of cases based on the current value for the relevant HTML element
		3. The values for this number of cases are retrieved from their HTML elements and an array with these inputs is made
		4. The python compute function (in the python code running on the server) is called, with the array as a parameter
		5. JS waits for the python function to give it the graphs it expects before continuing (`await fetch . . .`)
	2. A Gunicorn worker starts doing the python compute function  
		1. The array sent to it is received and formatted as a NumPy array
		2. phys predicts results using this array, and stores results as properties of itself
		3. phys does necessary computations and renders the contour and scatter plots for physics results
		4. These get saved as data with a specific name to be sent back to JS
		5. Repeat steps 9.2.3 and 9.2.4 for bact
		6. Close all matplotlib plots (to avoid memory leaks)
		7. It returns the package of data that will be sent to JS
	3. JS (on your browser) receives the data it was awaiting
		1. The HTML elements which are supposed to contain graphs are set to have their graphs
		2. These elements are revealed
		3. The spinner stops spinning
10. You look at the contour graphs and manipulate the timestamp slider
	1. JS debounces - it starts a timer when your mouse starts moving, and if it's been long enough since any movement, it proceeds to the next step. 
	2. Using the timestamp value as a parameter, this function calls a python function on the server to update contour plots. 
		1. This task is picked up by one of the Gunicorn workers 
		2. The python function renders a new contour plot and sends it to the JS code
		3. The JS code receives it and sets the HTML element for the graph to the graph it received
11. Repeat steps 6-8, 9 and 10 as many times as you would like


# Remaining issues
## Short term
Right now, the main thing I am trying to fix is that when the server is overloaded (which happens at what seems like an unreasonably low threshold), the timestamp slider for the contour plots (and, strangely, nothing else) crashes. I believe this is an issue with the Gunicorn settings, and will attempt to fix this before I leave for the summer. 

At the time of writing this, I also haven't yet linked the buttons for the number of cases to the buttons selecting which cases, such that unused cases stay hidden. 

Once both of these are fixed, Debmalya and I would like to separate the compute function into one for the physics and one for the safety, so that changing only the safety parameters and clicking compute does not result in the model running another prediction of everything. This will significantly improve performance. 
## Medium term
After that, many of the remaining issues that absolutely should be fixed are aesthetic. They include: 
- Graphs need to display larger on desktop
- Fix titles and labels
- The page doesn't have an icon
- Most issues related to graphic design

Once the page looks more presentable, it needs to be linked on the lab website (or wherever you prefer to link it). 

After that, some other tasks worth doing might include: 
- Setting up SSL encryption. This is the difference between HTTP and HTTPS and is the reason that the website shows up as 'Not Secure' on some browsers. 
- Allow the user to save cases locally, either as graphs or as data
## Long term
Debmalya and I have considered replacing the python matplotlib graphs with Plotly.js graphs. This would likely improve performance by having all of the graphs be rendered client-side, and would also create the potential to improve the graph interface significantly. Since unlike matplotlib, Plotly is in JavaScript and is designed to have mobile support, we could potentially allow the user to zoom in on areas of the graph, click on data points, etc., in a way that is not feasible with static matplotlib graph images. 

# Notes for a possible future developer
## General workflow
Many of the features I re-added or added at some point caused behavior that differed between running the app locally on Flask versus on the server using Gunicorn. As such, the following is generally how I've been handling debugging and new features: 
### 1. Test in Flask
This ensures that the app itself works okay. This is done the same way as with any python application, the only difference being that the frontend is on a link that your compiler will give you. I generally run it in the terminal using `py computations_graphs.py` in its virtual environment. Debugging python issues can be done in the terminal as you would normally; debugging JS issues involves the console, which can be accessed with Ctrl+Shift+I. If you clicked reload and nothing seemed to change, try Ctrl+Shift+R, to clear the cache for that tab. 

### 2. Test locally in Gunicorn
This helps distinguish if the difference in behavior between your local version and the server is due to the server or Gunicorn, and is an easier intermediate step than testing directly on the server. 
Gunicorn only works in Linux. I have it installed as a python package in a virtual environment within Windows Subsystem for Linux (WSL), and will just activate that virtual environment in WSL, then navigate to computations_graphs.py. To run it, the command is `gunicorn computations_graphs:app 127.0.0.1:8000`. You can also add in parameters about the number of workers, threads, etc. 

### 3. Test on server
To test the latest version on the server, you need to: 
1. Log into the server. The server can be accessed remotely from your WSL terminal using an SSH key, where one end is on your computer and the other is on the server. The command (for me) is, ` ssh -i ~/.ssh/hetz 'root@178.156.195.184'`. The SSH key setup is usually done while setting up the server, which is what I did. My account on it is the root account. **I will need to upload the SSH key of anyone else who needs to access it.**
2. `git pull` it. This can be done using a temporary passkey from your GitHub account or a permanent SSH key, linking that copy of the repo to your account for authentication. 
3. Restart the systemd daemon running the app, using `sudo systemctl restart dryingapp`
4. Try accessing the app from your browser. If necessary, do this with some form of logging on in the server. 

## Troublesome parts of the app

### venv, TensorFlow and Python versions
Last semester, to be able to run Debmalya's code, I needed to create a virtual environment with a previous version of Python due to the version of TensorFlow used. I believed I used pyenv to do this. I use a venv virtual environment; Debmalya did this using conda. Either works, but one of us will likely need to assist you in setting up the virtual environment. 
### Flask and JavaScript
I am still learning JavaScript, and I have had the most success writing out what I want in pseudocode and having Claude put that in JavaScript. Claude is a lot worse at anything deployment-related than just code, so you do need to be able to line by line debug the JavaScript yourself. 
For Flask, the app has two important instances of Flask code - the compute function and the functions to update the contours. Both use the `fetch` pattern, described above in the [[#Example traceback]] and in the Flask docs (https://flask.palletsprojects.com/en/stable/patterns/javascript/)

### HTML and the MDB template
The MDB docs, available at https://mdbootstrap.com/docs/standard/templates/ are decent enough, and if you explicitly tell Claude to use existing HTML classes, it will do so. 

### Gunicorn, Nginx and systemd
These settings are all controlled through the systemd service file, which can be accessed using ` nano /etc/systemd/system/dryingapp.service`. Unfortunately I am still learning the ins and outs of Gunicorn and don't have much advice about this stuff. 