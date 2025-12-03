import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import matplotlib.patches as patches
from matplotlib import gridspec

from genericBigelow0 import singlePtData


class Rectmaker: 
    def __init__(self, **kwargs):
        super().__init__()

    def midpoint_plots(self):
            
            self.df=singlePtData('SampleData/T-Mangonm_n_400.csv', 'SampleData/cl-Mangonm_n_400.csv', 1776)
            print(self.df)
            '''Create the initial matplotlib plot'''
            # self.graphTab=BoxLayout(orientation='vertical', size_hint=(1, 0.1))
            
            # # Create the plot
            # self.mdptT = np.empty([1, 1221])
            # self.mdptT = self.transmulthTtil_padded_dec[0,:,14, 0]
            # print(self.mdptT)
            
            # self.mdptcl = np.empty([1, 1221])
            # self.mdptcl = self.transmulthcltil_padded_dec[0,:,14, 0]
            # print(self.mdptcl)
            self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
            
            self.figpnt,self.axespnt=plt.subplots(nrows=1,ncols=2,figsize=(12,5))
            # self.pntpltT=self.axespnt[0].plot(self.inputtime, self.mdptT-273.15,'r^',markersize=3,label='Ensemble')
            self.pltpntT1=self.axespnt[0].plot(self.df['timestamp'],self.df['temperature']-273,'r^',markersize=3,label='Ensemble')
            # pltpntT1=axespnt[0].plot(tstpch,stpltT1C[40*9+19]-273,'b*',markersize=3, label='Best interval model')
            # self.pntpltcl=self.axespnt[1].plot(self.inputtime,self.mdptcl,'r^',markersize=3,label='Ensemble')
            self.pltpntcl1=self.axespnt[1].plot(self.df['timestamp'],self.df['cl'],'r^',markersize=3,label='Ensemble')
            # pltpntcl1=axespnt[1].plot(tstpch,stpltclxm1[40*9+19]*Xo*(1-por)*rhop/0.018,'bo',markersize=3,label='Best interval model')
            self.axespnt[0].set_xlabel(r'Time (hr)')
            self.axespnt[0].set_ylabel(r'Temperature $\left(^oC\right)$')
            self.axespnt[0].set_title('Mid point temperature vs time')
            self.axespnt[1].set_xlabel(r'Time (hr)')
            self.axespnt[1].set_ylabel(r'Moisture concentration $\left(\frac{mol}{m^3}\right)$')
            self.axespnt[1].set_title('Mid point water concentration vs time')
            self.axespnt[0].legend()
            self.axespnt[1].legend()
            plt.tight_layout()
            plt.show() 
            # stlt.header('Plots at the midpoint of the domain')
            # stlt.pyplot(figpnt)
    def predrawn_plots(self):
        
        print("=== Starting predrawn_plots ===")
    
        # self.bigelow_data()
        # print("bigelow_data completed")
        
        # self.arrhenius_data()
        # print("arrhenius_data completed")
        
        for i in range(3): 
            name = "df" + str(i)
            pathT = "SampleData/T-Mangonm_n_" + str((400-i)) + ".csv"
            pathcl = "SampleData/cl-Mangonm_n_" + str((400-i)) + ".csv"
            setattr(self, name, singlePtData(pathT, pathcl, 1776))
            
        self.inputtime = np.array(list(range(0,201))+list(range(205,2005,5))+list(range(2020,10020,20))+list(range(10100,36100,100))).reshape(1221,-1)
        
               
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
            df_i = getattr(self, "df"+str(i))
            
            print(f"Plotting data for case {i}")
            print(f"inputtime shape: {self.inputtime.shape}")
            print(f"log_red_0 shape: {df_i.shape}")
            # print(f"log_red_arr shape: {self.log_red_arr.shape}")
            # plot() returns a list, so we append the first element [0]
            
            
            
            blpnt = self.axesbact[0].plot(self.inputtime/3600, df_i['temperature'], 
            # blpnt = self.axesbact[0].plot(self.inputtime/3600, self.log_red_0[i], 
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            arpnt = self.axesbact[1].plot(self.inputtime/3600, df_i['cl'],
            # arpnt = self.axesbact[1].plot(self.inputtime/3600, self.log_red_arr[i],
                                color=colors[i], marker=markers[i], markersize=3, 
                                label=labels[i], linestyle='none')
            
            self.pntpltbl.append(blpnt[0])  # Append the Line2D object
            self.pntpltar.append(arpnt[0])

        
        right_offset = self.axesbact[1].get_position()
        left_offset = self.axesbact[0].get_position()
        bboxes = [left_offset, right_offset] 
        print("right offset: ", right_offset, " left offset: ", left_offset)
        
        # for ease, we will say each plot is from 0 to 1 in both directions. 
        rel_pos_center = np.array([0.2, 0.9])
        # self.asp_ratio = self.phys_unit.mesh_aspect_ratio
        self.asp_ratio = .5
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
        
        rect = patches.Rectangle((rel_xy0[0], rel_xy0[1]), rel_dims[0], rel_dims[1], 
                          edgecolor='black', # linewidth=1,
                          fill=False, # alpha=0.4,
                          transform=self.axesbact[0].transAxes)  # This is the key addition

        # abs_pos_center = rel_pos_center.transAxes
        
        self.axesbact[0].plot(rel_pos_center[0], rel_pos_center[1], 
                      marker='o', markersize=5, color='red',
                      transform=self.axesbact[0].transAxes)
        # rect = patches.Rectangle((input_rect_xy[0], input_rect_xy[1]), input_rect_dims[0], input_rect_dims[1], 
                                    # linewidth=1.5, edgecolor='black', 
                                    # facecolor='lightgray', alpha=0.4)
                                    
        self.axesbact[0].add_patch(rect)
       
    
        self.axesbact[0].set_title('Bigelow Model')
        self.axesbact[1].set_title('Arrhenius Model')
        self.axesbact[0].set_xlabel(r'Time(hr)')
        self.axesbact[1].set_xlabel(r'Time(hr)')
        self.axesbact[0].set_ylabel(r'Log reduction in cfu')
        self.axesbact[1].set_ylabel(r'Log reduction in cfu')
        
        
        plt.show() 
    
       
            
def main(): 
    recter = Rectmaker()
    recter.predrawn_plots()
    
if __name__ == "__main__":
    main().run()