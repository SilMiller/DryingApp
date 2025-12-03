import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
            
def main(): 
    recter = Rectmaker()
    recter.midpoint_plots()
    
if __name__ == "__main__":
    main().run()